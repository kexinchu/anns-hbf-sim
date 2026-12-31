"""Time a factorial A/B with common graph, per-query decisions and actual GPU payloads."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import cupy as cp
import numpy as np
import cuvs
from cuvs.neighbors import cagra

HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parents[1] / "laion-ivf-rabitq/tier-frontier"
sys.path.insert(0, str(FRONTIER))
from spann30_staged import gap, extend_fixture, known_demands
from spann30_query import Search, B, K, LIMIT, TILE
from spann30_media import demand_ms

ROOT = Path("build/tier30/spann")


def elapsed(start):
    return (perf_counter_ns() - start) / 1e6


def publish(search, neighbors, dist, p, host):
    # This is the same selection and list setup as Search.route, with a choice
    # of where the small post-routing sort and gather execute.
    start = perf_counter_ns()
    xp = np if host else cp
    if host:
        neighbors, dist = neighbors.get(), dist.get()
    order = xp.argsort(dist, axis=1, kind="stable")
    rank = xp.take_along_axis(neighbors, order, axis=1)
    scores = xp.take_along_axis(dist, order, axis=1)
    if not host:
        rank, scores = rank.get(), scores.get()
    cap = scores[:, :1] * 1.8
    active = (scores <= cap) | (cap <= .1)
    active &= search.counts[rank] > 0
    owner = np.broadcast_to(np.arange(B, dtype="i4")[:, None], (B, p))[active]
    requested = rank[active]
    unique, inverse = np.unique(requested, return_inverse=True)
    counts = search.counts[requested]
    ends = np.cumsum((counts + TILE - 1) // TILE, dtype="i4")
    per_query = np.cumsum(active.sum(1), dtype="i4")
    headkeys = (scores[:, :K].copy().view("u4").astype("u8") << 32) | search.ids[rank[:, :K]]
    pages = search.offsets[unique+1] - search.offsets[unique]
    slots = np.cumsum(np.r_[0, pages], dtype="i4")[:-1]
    plan = dict(rank=rank, active=active, owner=owner, unique=unique, inverse=inverse,
                counts=counts, ends=ends, per_query=per_query, headkeys=headkeys,
                pages=pages, slots=slots, distances=scores)
    return plan, elapsed(start)


def trial(search, batch, p, fixture, waits, kernels, first, warm):
    params, neighbors, dist = search.configure(p)
    start = perf_counter_ns()
    search.q.set(batch)
    cagra.search(params, search.index, search.q, p, neighbors=neighbors, distances=dist,
                 resources=search.resources)
    search.head_score(((p+7)//8, B), (256,), (search.hvec, search.q, neighbors, np.int32(p), dist))
    cp.cuda.Stream.null.synchronize()
    graph_ms = elapsed(start)
    plans, pub, output, scan = [[None, None] for _ in range(4)]
    for i in (first[0], 1-first[0]):
        plans[i], pub[i] = publish(search, neighbors, dist, p, i)
    plan = plans[0]
    for key in plan:
        if not np.array_equal(plan[key], plans[1][key]):
            raise ValueError(f"publication differs in {key}")
    lists = plan["unique"]
    missing = set(lists).difference(fixture["heads"])
    if missing:
        fixture["keys"], fixture["slots"] = extend_fixture(
            search, fixture["keys"], fixture["slots"], missing)
        fixture["heads"].update(missing)
    key = lists.astype("u4", copy=False).tobytes()
    if key not in waits:
        waits[key] = demand_ms(search.offsets[lists], search.offsets[lists+1])
    wait = waits[key]
    for i in (first[1], 1-first[1]):
        gap(wait)
        search.tile_top, search.list_top = kernels[i]
        output[i], scan[i] = search.score(plan, fixture["keys"], fixture["slots"])
    if not np.array_equal(output[0], output[1]):
        raise ValueError("Top-10 order/IDs differ")
    if warm:
        return
    if (np.diff(np.sort(output[0], axis=1), axis=1) == 0).any():
        raise ValueError("duplicate neighbors")
    return (graph_ms, *pub, wait, *scan, int(plan["pages"].sum()), len(missing)), plan, output


def main(out, smoke):
    cfg = json.loads((HERE.parent/"configs/paired.json").read_text())
    n, repeat = (32, 1) if smoke else (cfg["queries"], cfg["repeat"])
    p = cfg["probes"]
    q = np.load("build/laion-ivf/graph-v1/query.npy")[:n]
    gt = np.load("build/laion-ivf/scale/data/30m.gt.npy")[256:256+n]
    print(json.dumps(dict(n=n, query_sha256=sha256(q.tobytes()).hexdigest(),
          truth_sha256=sha256(gt.tobytes()).hexdigest(), numpy=np.__version__, cupy=cp.__version__,
          cuda_runtime=cp.cuda.runtime.runtimeGetVersion(), cuvs=cuvs.__version__)), flush=True)
    search = Search(ROOT, resident_fixture=True)
    source = (FRONTIER/"spann30_query.cu").read_text() + "\n" + (HERE/"warp.cu").read_text()
    module = cp.RawModule(code=source, options=("-std=c++17",))
    kernels = [(search.tile_top, search.list_top),
               (module.get_function("warp_tile"), module.get_function("warp_list"))]
    known, waits = known_demands(ROOT, [p])
    rng = np.random.default_rng(cfg["seed"])
    orders = rng.integers(0, 2, size=(n//B, 2))
    rows, ids, ranks, masks = [], [], [], []
    group_size = cfg["block"]
    for rep in range(repeat):
        order = rng.permutation(np.arange(0, n, B))
        for g, start in enumerate(range(0, len(order), group_size)):
            batch_ids = order[start:start+group_size]
            heads = set()
            for j in batch_ids:
                heads.update(known[j])
                heads.update(search.route(q[j:j+B], p)["unique"])
            keys, slots = search.fill([dict(unique=np.array(sorted(heads), dtype="u4"))])
            fixture = dict(heads=heads, keys=keys, slots=slots)
            warmup = cfg["warmups"]
            for k, j in enumerate([*batch_ids[-warmup:], *batch_ids]):
                first = orders[j//B] ^ rep
                result = trial(search, q[j:j+B], p, fixture, waits, kernels, first, k < warmup)
                if k < warmup:
                    continue
                times, plan, answers = result
                hits = (answers[0][:,:,None] == gt[j:j+B,None,:]).any(1).sum()
                rows.append((rep, j, g, *first, *times, hits, search.peak))
                ids.append(answers)
                ranks.append(plan["rank"])
                masks.append(plan["active"])
                if g % 6 == 0 and k == len(batch_ids)+warmup-1:
                    search.audit(q[j:j+B], plan, fixture["keys"], fixture["slots"], answers[1])
                    print("rep",rep,"group",g,"audited",j,"peak",search.peak,flush=True)
        print("pass",rep+1,"completed",flush=True)
    assert len(rows)==repeat*n//B and search.peak<=LIMIT
    np.savez_compressed(out/"batches.npz", data=np.asarray(rows), ids=np.asarray(ids),
                        heads=np.asarray(ranks), active=np.asarray(masks), columns=[
                            'repeat','query_offset','group','pub_first','scan_first','graph_ms',
                            'gpu_pub_ms','host_pub_ms','hbf_ms','old_ms','warp_ms','pages',
                            'missing','hits','peak_bytes'])
    print("complete",len(rows),"batches",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    parser.add_argument("--smoke",action="store_true")
    args = parser.parse_args()
    main(args.output,args.smoke)

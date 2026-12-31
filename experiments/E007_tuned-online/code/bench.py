"""Compare SPANN postings with real, per-request head search and exact reranking."""
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
import argparse
import json
import sys

import cupy as cp
import cuvs
from cuvs.neighbors import cagra
import numpy as np

HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parents[1]/"laion-ivf-rabitq/tier-frontier"
sys.path.extend([str(FRONTIER),str(HERE.parents[1]/"E002_adaptive-postings/code")])
from online import Policy
from spann30_staged import extend_fixture, gap, known_demands
from spann30_query import B, K, LIMIT, TILE, Search
from spann30_media import demand_ms

BASE = Path("build/tier30/spann")
CFG = json.loads((HERE.parent/"configs/paired.json").read_text())
ARMS = ["prefix40", "prefix44", "adaptive", "direct40", "direct44"]


def elapsed(start):
    return (perf_counter_ns()-start)/1e6


def route(search, batch, width):
    params, neighbors, dist = search.configure(width)
    start = perf_counter_ns()
    search.q.set(batch)
    cagra.search(params, search.index, search.q, width, neighbors=neighbors,
                 distances=dist, resources=search.resources)
    search.head_score(((width+7)//8, B), (256,),
                      (search.hvec, search.q, neighbors, np.int32(width), dist))
    ids, values = neighbors.get(), dist.get()
    order = np.argsort(values, axis=1, kind="stable")
    return (np.take_along_axis(ids, order, axis=1),
            np.take_along_axis(values, order, axis=1), elapsed(start))


def plan_pages(search, policy, rank, scores, arm):
    start = perf_counter_ns()
    if arm == "adaptive":
        active = policy(rank, scores)
    else:
        limit = int(arm[-2:])
        cap = scores[:, :1] * np.float32(CFG["ratios"][str(limit)])
        active = ((np.maximum.accumulate(scores, axis=1) <= cap) | (cap.astype("f8") <= .1)) & (search.counts[rank] > 0)
        active[:,limit:] = False
    select = elapsed(start)
    owner = np.broadcast_to(np.arange(B,dtype="i4")[:,None], rank.shape)[active]
    requested = rank[active]
    unique, inverse = np.unique(requested, return_inverse=True)
    counts = search.counts[requested]
    ends = np.cumsum((counts+TILE-1)//TILE, dtype="i4")
    per_query = np.cumsum(active.sum(1),dtype="i4")
    headkeys = (scores[:,:K].copy().view("u4").astype("u8")<<32) | search.ids[rank[:,:K]]
    pages = search.offsets[unique+1]-search.offsets[unique]
    slots = np.cumsum(np.r_[0,pages],dtype="i4")[:-1]
    plan = dict(rank=rank,active=active,owner=owner,unique=unique,inverse=inverse,
                counts=counts,ends=ends,per_query=per_query,headkeys=headkeys,pages=pages,slots=slots)
    return plan, select, elapsed(start)


def run(output, smoke):
    n, repeats = (32,1) if smoke else (CFG["queries"],CFG["repeat"])
    q = np.load("build/laion-ivf/graph-v1/query.npy")[:n]
    truth = np.load("build/laion-ivf/scale/data/30m.gt.npy")[256:256+n]
    print(json.dumps(dict(query_sha=sha256(q.tobytes()).hexdigest(),truth_sha=sha256(truth.tobytes()).hexdigest(),
                     cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),numpy=np.__version__,
                     cupy=cp.__version__,cuvs=cuvs.__version__)),flush=True)
    search = Search(BASE,resident_fixture=True)
    policy = Policy(search.counts,search.offsets)
    saved, waits = known_demands(BASE,[34,35,64])
    rng = np.random.default_rng(CFG["seed"])
    orders = [rng.permutation(3) for _ in range(n//B)]
    shared = [rng.permutation(3) for _ in range(n//B)]
    data, ids, heads, masks, distances = [], [], [], [], []
    for rep in range(repeats):
        sequence = rng.permutation(np.arange(0,n,B))
        for group, begin in enumerate(range(0,len(sequence),CFG["block"])):
            offsets = sequence[begin:begin+CFG["block"]]
            superset = set()
            for lo in offsets:
                superset.update(saved[lo])
                route(search,q[lo:lo+B],64)
            uniq, dest = search.fill([dict(unique=np.array(sorted(superset),dtype="u4"))])
            warm = CFG["warmups"]
            for step, lo in enumerate([*offsets[-warm:], *offsets]):
                batch = q[lo:lo+B]
                routes = orders[lo//B][::(-1 if rep else 1)]
                for route_index, group_id in enumerate(routes):
                    width = (64,40,44)[group_id]
                    rank, scores, route_ms = route(search,batch,width)
                    trials = shared[lo//B][::(-1 if rep else 1)] if width==64 else [group_id+2]
                    for pos, arm_id in enumerate(trials):
                        plan, select, publish = plan_pages(search, policy, rank, scores, ARMS[arm_id])
                        needed = plan["unique"]
                        missing = set(needed).difference(superset)
                        if missing:
                            uniq, dest = extend_fixture(search,uniq,dest,missing)
                            superset.update(missing)
                        key = needed.astype("u4",copy=False).tobytes()
                        if key not in waits:
                            waits[key] = demand_ms(search.offsets[needed],search.offsets[needed+1])
                        wait = waits[key]
                        gap(wait)
                        ans, score = search.score(plan,uniq,dest)
                        if step<warm:
                            continue
                        hits = (ans[:,:,None]==truth[lo:lo+B,None,:]).any(1).sum()
                        data.append((rep,lo,arm_id,group,route_index,pos,route_ms,select,publish,wait,
                                     score,plan["pages"].sum(),len(plan["owner"]),plan["counts"].sum(),
                                     hits,len(missing),search.peak))
                        ids.append(ans)
                        pad = ((0,0),(0,64-width))
                        heads.append(np.pad(rank.astype("i4"),pad,constant_values=-1))
                        masks.append(np.pad(plan["active"],pad))
                        distances.append(np.pad(scores,pad))
                        if group%8==0 and step==len(offsets)+warm-1:
                            search.audit(batch,plan,uniq,dest,ans)
            if group%4==0:
                print("pass",rep,"group",group,"peak",search.peak,flush=True)
    assert search.peak<=LIMIT and len(data)==n//B*repeats*len(ARMS)
    np.savez_compressed(output/"batches.npz",arms=ARMS,data=data,ids=ids,heads=heads,active=masks,
                        distances=distances,columns=["repeat","query_offset","arm","group","route_order",
                        "arm_order","route_ms","selection_ms","publish_ms","hbf_ms","score_ms","pages",
                        "lists","records","hits","extra_reads","peak_bytes"])
    print("completed",len(data),"observations",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    parser.add_argument("--smoke",action="store_true")
    a=parser.parse_args()
    run(a.output,a.smoke)

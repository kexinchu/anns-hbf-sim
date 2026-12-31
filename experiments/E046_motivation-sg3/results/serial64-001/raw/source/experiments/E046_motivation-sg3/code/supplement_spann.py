"""SPANN E028 supplemental points: fresh routing, historical aggregate calibration.

Missing raw E028 files cannot be recovered from git. Never use these estimates
as observed per-batch service times, tail latency, or measured full searches.
"""
import argparse
import csv
import json
import sys
from pathlib import Path
import subprocess

import numpy as np
from trace_spann import BASE, B, ROOT, Q, GT, NB, N, K, digest, sha256
sys.path.insert(0, str(BASE.resolve()))
from spann30_query import Search
from spann30_media import demand_ms
from collect_spann import POSTINGS


def archival_data():
    path = "855c727:experiments/E028_recall-qps-30m/analysis/run-points.csv"
    body = subprocess.check_output(["git", "show", path])
    rows = {int(r["setting"].split("=")[1]): r for r in csv.DictReader(body.decode().splitlines())
            if r["method"] == "SPANN" and "spann-001" in r["source"]}
    assert set(rows) == set(POSTINGS)
    return rows, {path: sha256(body).hexdigest()}


def truth(gt):
    with np.load(ROOT / "validation/gt_final.npz") as d:
        ii = np.searchsorted(d["ids"], gt)
        np.testing.assert_array_equal(d["ids"][ii], gt)
        member, resident = d["heads"][ii], d["ids_that_are_heads"][ii]
    with np.load(ROOT / "directory.npz") as d:
        head_ids = d["heads"]
    def matches(h, active):
        direct = (head_ids[h[:, :K]][:, None, :] == gt[:, :, None]).any(2)
        belongs = (member[:, :, :, None] == h[:, None, None, :active.shape[1]].astype("i4")).any(2)
        return direct | ((belongs & active[:, None, :]).any(2) & ~resident)
    checks = 0
    for path in sorted((ROOT / "staged").glob("p*.npz")):
        with np.load(path) as f:
            h, a, ans = f["selected_heads"], f["active"], f["answers"]
        for rep in (0, 1):
            sl = slice(rep*N, (rep+1)*N)
            np.testing.assert_array_equal(matches(h[sl], a[sl]), (ans[sl, :, None] == gt[:, None, :]).any(1))
            checks += N*K
    assert checks == 368640
    print("archived GT-position checks", checks, flush=True)
    return matches


def generate(dest):
    dest.mkdir(exist_ok=True, parents=True)
    q, gt = np.load(Q)[:N], np.load(GT)[256:1280]
    rows, sources = archival_data()
    sources.update(query_1024_c_order=sha256(q.tobytes()).hexdigest(),
                   gt_256_to_1279_c_order=sha256(gt.tobytes()).hexdigest())
    assert sources["query_1024_c_order"].startswith("cbd05e552a87abbc")
    assert sources["gt_256_to_1279_c_order"].startswith("e5892f7430bd2fae")
    files = [ROOT / "directory.npz", ROOT / "posting_ids.i32", ROOT / "validation/gt_final.npz",
             BASE / "spann30_query.py", BASE / "spann30_query.cu", BASE / "spann30_media.cpp",
             *sorted((ROOT / "staged").glob("p*.npz"))]
    sources.update({str(p): digest(p) for p in files})
    valid = truth(gt)
    service = Search(ROOT, route_only=True)
    with np.load(ROOT / "directory.npz") as d:
        off, rec, head = d["offsets"], d["record_offsets"], d["heads"]
    ids = np.memmap(ROOT / "posting_ids.i32", "<i4", "r")
    assert len(ids) == rec[-1] and len(head) == len(off)-1
    for p in POSTINGS:
        service.route(q[:B], p)
    rng = np.random.default_rng(123871)
    for p in POSTINGS:
        packets = []
        for rep in (0, 1):
            plans = [None] * NB
            for b in rng.permutation(NB):
                plans[b] = service.route(q[b*B:(b+1)*B], p)
            ranks = np.concatenate([z["rank"] for z in plans])
            active = np.concatenate([z["active"] for z in plans])
            hits = valid(ranks, active)
            sizes = np.array([z["pages"].sum() for z in plans], "<i8")
            cuts = np.r_[0, np.cumsum(sizes)]
            pages = np.empty(cuts[-1], "<u4")
            useful = np.zeros(NB, "<f8")
            wait = np.zeros(NB, "<f8")
            for b, z in enumerate(plans):
                hs = z["unique"]
                lengths = z["pages"]
                assert len(hs) and np.all(hs[:-1] < hs[1:])
                wait[b] = demand_ms(off[hs], off[hs+1]) * 1000
                start = np.cumsum(lengths, dtype="<i8") - lengths
                out = pages[cuts[b]:cuts[b+1]]
                out[:] = np.arange(len(out), dtype="<u4")
                out += np.repeat((off[hs] - start).astype("<u4"), lengths)
                assert np.all(out[1:] > out[:-1])
                np.testing.assert_array_equal(out[start], off[hs])
                np.testing.assert_array_equal(out[start + lengths - 1]+1, off[hs+1])
                records = np.concatenate([ids[rec[h]:rec[h+1]] for h in hs])
                records.sort()
                useful[b] = 1024 * (1 + np.count_nonzero(records[1:] != records[:-1]))
            assert np.all(useful <= sizes * 4096)
            packets.append(dict(method="spann", config=f"lists={p}", repeat=rep+(2 if p==35 else 0),
                                estimated=1, recall=hits.mean(), pages=pages, cuts=cuts,
                                batch=np.arange(NB,dtype="<i4"), overlap_us=np.zeros(NB,"<f8"),
                                useful_bytes=useful, old_wait_us=wait, selected_heads=ranks, active=active,
                                gt_hits=hits, fresh_route_us=1000*np.array([z["route_ms"] for z in plans]),
                                scored_bytes=1024*np.array([z["counts"].sum() for z in plans], "<f8"),
                                sources_sha256=json.dumps(sources,sort_keys=True)))
        old = rows[p]
        pooled = float(old["mean_batch_ms"]) * 1000
        wait = np.mean([packet["old_wait_us"] for packet in packets])
        app = pooled - wait
        assert app > 0
        for packet in packets:
            # This represents a pooled service-time estimate and carries no
            # information about the actual per-batch timing distribution.
            packet.update(base_us=np.full(NB, app), archive_recall=float(old["recall_at_10"]),
                          aggregate_us=pooled, aggregate_source=old["source"])
            with (dest / f"spann_p{p:03d}_r{packet['repeat']}.npz").open("xb") as out:
                np.savez(out, **packet)
        print("lists",p,"new/old recall",np.mean([x["recall"] for x in packets]),
              old["recall_at_10"],"pages",sum(len(x["pages"]) for x in packets),
              "old wait (us)",wait,"estimated app (us)",app,flush=True)


def audit_score(dest):
    q, gt = np.load(Q)[:N], np.load(GT)[256:1280]
    valid = truth(gt)
    service = Search(ROOT, resident_fixture=True)
    # Predeclared first eight B4 batches only. Host fixture I/O outside score timing.
    batches = [service.route(q[lo:lo+B], 35) for lo in range(0, N, B)]
    hits = valid(np.concatenate([z["rank"] for z in batches]),
                 np.concatenate([z["active"] for z in batches]))
    for i in range(8):
        lo = B*i
        plan = service.route(q[lo:lo+B], 35)
        unique, dests = service.fill([plan])
        _, _ = service.score(plan, unique, dests)
        answer, score = service.score(plan, unique, dests)
        pos = (answer[:, :, None] == gt[lo:lo+B, None, :]).any(1)
        service.audit(q[lo:lo+B], plan, unique, dests, answer)
        print("exact FP64-checked batch",i,"hits",pos.sum(),"score (ms)",score,flush=True)
        with (dest / f"exact-{i:03d}.npz").open("xb") as f:
            np.savez(f, answer=answer, score_ms=score, ranking=plan["rank"], active=plan["active"],
                     logical_pages=plan["pages"].sum(), peak_vram=service.peak, hits=pos,
                     earlier_coverage=hits[lo:lo+B])
        assert service.peak <= 7 * (1 << 30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if args.audit:
        audit_score(args.dest)
    else:
        generate(args.dest / "traces")

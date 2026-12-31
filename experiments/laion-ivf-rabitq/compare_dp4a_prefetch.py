"""Replay candidate-ready prefetch using each measured search's own IDs and FP32 rerank."""
import argparse
import csv
import fcntl
from pathlib import Path

import numpy as np

from compare_hbf_prefetch import BATCHES, timeline
from graph_hbf_ab import DIM, PAYLOAD_QUERIES, PAGES, Endpoint, Media, media_model
from run import recall


def measure(root, out, arm, candidates, chunk, queries, truth, warm, fast, repeats):
    previous = root / "graph-v1"
    method = "graph-rabitq" if arm == "graph-cluster" else arm
    ep = Endpoint(root, previous, method, chunk, 40, 28,
                  root / "ivf-precision-v1/int8-dp4a/native.so", candidates=candidates)
    if arm in ("ivf", "graph-cluster"):
        ep.base = np.load(root / "layout-v1/base-cluster.npy", mmap_mode="r").reshape(PAGES, 2, DIM)
        ep.physical_slots = np.load(root / "layout-v1/slot-by-id.npy")
    stride = min(chunk, PAYLOAD_QUERIES)
    groups = len(queries) // stride
    search = np.empty((repeats, len(queries) // chunk), dtype="i8")
    io = np.empty((repeats, groups), dtype="i8")
    gpu, pages = np.empty_like(io), np.empty_like(io)
    hits = np.empty((repeats, len(queries)), dtype="i4")
    dummy = Media(None, out)
    media = Media(None, out, fast=fast)
    name = f"{arm}-r{candidates}-c{chunk}"
    try:
        for _ in range(5):
            ep.batch(warm[:chunk], dummy, False)
        for rep in range(repeats):
            fast.reset(True)
            for i, first in enumerate(range(0, len(queries), chunk)):
                search[rep, i] = ep.upload(queries[first:first + chunk], dummy) + ep.select(dummy)
                for offset in range(0, chunk, stride):
                    pos = first + offset
                    group = pos // stride
                    media.begin()
                    answer, gpu[rep, group], io[rep, group], _ = ep.rerank_group(offset, media)
                    pages[rep, group] = media.requests
                    gold = truth[pos:pos + stride]
                    hits[rep, pos:pos + stride] = (answer[:, :, None] == gold[:, None, :]).any(axis=1).sum(axis=1)
                    if rep == 0 and group in (0, groups // 2):
                        ids = ep.hids[offset:offset + stride].copy()
                        assert recall(answer, gold) == recall(ids, gold)
                        np.savez(out / f"{name}-sample{group}.npz", ids=ids, answer=answer.copy(), pos=pos)
            print(name, "pass", rep + 1, "recall", hits[rep].mean() / 10, flush=True)
    finally:
        ep.close()
    np.savez(out / f"{name}.npz", search=search, io=io, rerank=gpu, pages=pages, hits=hits)
    return search, io, gpu, pages, hits


def summarize(arm, candidates, batch, chunk, trace):
    search, reads, reranks, pages, hits = trace
    stride = min(chunk, PAYLOAD_QUERIES)
    times, half_hbf, half_gpu = [], [], []
    for s, h, r in zip(search, reads, reranks):
        for first in range(0, hits.shape[1], batch):
            sc = s[first // chunk:(first + batch) // chunk]
            sl = slice(first // stride, (first + batch) // stride)
            rd, rr = h[sl], r[sl]
            def run(x, y, z):
                return timeline(x, y, z, chunk // stride)[0]
            wall = run(sc, rd, rr)
            assert max(sc.sum() + rr.sum(), rd.sum()) <= wall <= sc.sum() + rr.sum() + rd.sum()
            times.append(wall)
            half_hbf.append(run(sc, rd // 2, rr))
            half_gpu.append(run(sc // 2, rd, rr))
    ms = np.array(times) / 1e9
    return dict(arm=arm, top=candidates, batch=batch, chunk=chunk,
                recall10=hits.mean() / 10, mean_ms=ms.mean(), p50_ms=np.median(ms),
                qps=batch * 1000 / ms.mean(), pages_per_query=pages.mean() / stride,
                search_ms=search.mean() * (batch // chunk) / 1e9,
                hbf_ms=reads.mean() * (batch // stride) / 1e9,
                rerank_ms=reranks.mean() * (batch // stride) / 1e9,
                speedup_half_hbf=np.mean(times) / np.mean(half_hbf),
                speedup_half_search=np.mean(times) / np.mean(half_gpu),
                distinct_batches=hits.shape[1] // batch, passes=len(search))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--graph-cluster-control", action="store_true",
                   help="measure graph search with the IVF arm's clustered full-vector layout")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    prev = a.root / "graph-v1"
    queries, truth = (np.load(prev / f"{key}.npy") for key in ("query", "truth"))
    assert queries.shape == (4096, DIM) and truth.shape == (4096, 10)
    warm = np.load(a.root / "data/query.npy")[:128]
    fast = media_model(prev / "hbf_read.so")
    rows = []
    with (a.root / "hbf-gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        arms = ((64, "graph-cluster"), (256, "graph-cluster")) if a.graph_cluster_control else (
            (64, "ivf"), (64, "graph-rabitq"), (256, "graph-rabitq"), (256, "ivf"))
        for chunk in (128, 32, 1):
            for candidates, arm in arms:
                trace = measure(a.root, a.out, arm, candidates, chunk, queries, truth,
                                warm, fast, a.repeats)
                for batch in BATCHES:
                    if min(batch, 128) == chunk:
                        rows.append(summarize(arm, candidates, batch, chunk, trace))
                with (a.out / "comparison.csv").open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=rows[0])
                    writer.writeheader()
                    writer.writerows(sorted(rows, key=lambda r: (r["batch"], r["top"], r["arm"])))

if __name__ == "__main__":
    main()

"""Replay measured IVF and graph batches with bounded candidate-ready HBF prefetch."""
import argparse
import csv
import fcntl
import json
from pathlib import Path

import numpy as np

from graph_hbf_ab import Endpoint, IVF_QUERIES, Media, PAGES, PAYLOAD_QUERIES, media_model
from run import DIM, recall

BATCHES = (1, 32, 256, 4096)
ARMS = ("ivf", "graph-rabitq")
SLOTS = 2


def timeline(search, reads, reranks, groups_per_search, slots=SLOTS):
    """Run one GPU and one HBF service queue, with a bounded pool of payloads."""
    assert len(reads) == len(reranks) and len(search) * groups_per_search == len(reads)
    total_groups = len(reads)
    time = gpu_until = hbf_until = first_hbf = 0
    searches_started = searches_done = posted = received = reranked = 0
    gpu_job = None
    while reranked < total_groups:
        if gpu_until == time:
            if gpu_job == "rerank":
                reranked += 1
            elif gpu_job == "search":
                searches_done += 1
            gpu_job = None
        if hbf_until == time and received < posted:
            received += 1
        if (received == posted and posted < searches_done * groups_per_search
                and posted - reranked < slots):
            if posted == 0:
                first_hbf = time
            hbf_until = time + reads[posted]
            posted += 1
        if gpu_job is None:
            if received > reranked:
                gpu_job = "rerank"
                gpu_until = time + reranks[reranked]
            elif searches_started < len(search):
                gpu_job = "search"
                gpu_until = time + search[searches_started]
                searches_started += 1
        if reranked < total_groups:
            time = min(t for t in (gpu_until, hbf_until) if t > time)
    return time, first_hbf


def measure_search(root, previous, arm, queries, warm, chunk, frozen=None, repeats=1):
    ep = Endpoint(root, previous, arm, chunk, 40, 28, previous / "native256.so")
    dummy = Media(None, previous)
    try:
        ep.batch(warm[:chunk], dummy, True)
        samples = np.empty((repeats, len(queries) // chunk), dtype="i8")
        for rep in range(repeats):
            for index, off in enumerate(range(0, len(queries), chunk)):
                samples[rep, index] = ep.upload(queries[off:off + chunk], dummy) + ep.select(dummy)
                if frozen is not None:
                    frozen[off:off + chunk] = ep.hids
        return np.median(samples, axis=0).astype("i8")
    finally:
        ep.close()


def measure_payload(root, previous, layout, arm, queries, warm, fixed, stride, fast, repeats,
                    clustered=False):
    # All groups after B=1 have the same 32-query coalescing boundary.
    ep = Endpoint(root, previous, arm, stride, 40, 28, previous / "native256.so")
    dummy = Media(None, previous)
    if clustered:
        ep.base = np.load(layout / "base-cluster.npy", mmap_mode="r").reshape(PAGES, 2, DIM)
        ep.physical_slots = np.load(layout / "slot-by-id.npy")
    try:
        q = np.empty((len(queries) // stride, 3), dtype="i8")
        all_times = []
        for rep in range(repeats):
            fast.reset(True)
            media = Media(None, previous, fast=fast)
            ep.upload(warm[:stride], dummy)
            ep.hids[:] = fixed[:stride]
            ep.rerank_group(0, dummy)
            out = []
            for index, off in enumerate(range(0, len(queries), stride)):
                ep.upload(queries[off:off + stride], dummy)
                ep.hids[:] = fixed[off:off + stride]
                media.begin()
                ids, gpu, io, _ = ep.rerank_group(0, media)
                out.append(ids.copy())
                q[index] = io, gpu, media.requests
            all_times.append(q.copy())
            answer = np.concatenate(out)
        return np.median(all_times, axis=0).astype("i8"), answer
    finally:
        ep.close()


def search_chunks(arm, batch):
    if batch < 4096:
        return (batch,) if batch <= 32 else (128, 256)
    if arm == "ivf":
        return (128, IVF_QUERIES)
    return (128, 256, 512, 1024, 4096)


def run_arm(root, previous, layout, out, arm, queries, warm, truth, fast):
    if arm == "ivf":
        fixed = np.load(layout / "frozen-top256.npy")
    else:
        fixed = np.empty((len(queries), 256), dtype="i8")
    search = {
        4096: measure_search(root, previous, arm, queries, warm, 4096,
                             frozen=fixed if arm == "graph-rabitq" else None, repeats=3)
    }
    payload, answers = {}, {}
    for stride in (1, PAYLOAD_QUERIES):
        payload[stride], answers[stride] = measure_payload(
            root, previous, layout, arm, queries, warm, fixed, stride, fast,
            repeats=1 if stride == 1 else 3, clustered=arm == "ivf")
    assert np.array_equal(answers[1], answers[PAYLOAD_QUERIES])
    if arm == "ivf":
        assert np.array_equal(answers[1], np.load(layout / "b4096-ivf-cluster-top10.npy"))
    hit = recall(answers[1], truth)
    rows = []
    for batch in BATCHES:
        stride = min(batch, PAYLOAD_QUERIES)
        io, rerank, requests = payload[stride].T
        default_chunk = min(batch, IVF_QUERIES) if arm == "ivf" else batch
        sizes = search_chunks(arm, batch)
        for chunk in sizes:
            if chunk not in search:
                search[chunk] = measure_search(root, previous, arm, queries, warm, chunk,
                                               repeats=3 if chunk >= 128 else 1)
        baseline = search[4096] if batch == 4096 else search[default_chunk]
        serial = baseline.sum() + io.sum() + rerank.sum()
        for chunk in sizes:
            starts, durations = [], []
            for i in range(0, len(queries), batch):
                span = slice(i // stride, (i + batch) // stride)
                wall, first = timeline(
                    search[chunk][i // chunk:(i + batch) // chunk], io[span], rerank[span],
                    chunk // stride)
                starts.append(first)
                durations.append(wall)
            ceiling = max(io.sum(), search[chunk].sum() + rerank.sum())
            assert sum(durations) >= ceiling
            rows.append(dict(arm=arm, batch=batch, search_chunk=chunk, slots=SLOTS,
                             serial_qps=float(1e12 * len(queries) / serial),
                             prefetched_qps=float(1e12 * len(queries) / sum(durations)),
                             ceiling_qps=float(1e12 * len(queries) / ceiling),
                             p50_ms=float(np.median(durations) / 1e9),
                             first_hbf_mean_ms=float(np.mean(starts) / 1e9),
                             cuda_search_mean_ms=float(search[chunk].sum() * batch / len(queries) / 1e9),
                             hbf_mean_ms=float(io.sum() * batch / len(queries) / 1e9),
                             cuda_rerank_mean_ms=float(rerank.sum() * batch / len(queries) / 1e9),
                             pages_per_query=float(requests.mean() / stride),
                             recall_at_10=hit))
        print(arm, batch, [(r["search_chunk"], round(r["prefetched_qps"]))
                           for r in rows if r["batch"] == batch], flush=True)
    traces = dict(io1=payload[1], io32=payload[PAYLOAD_QUERIES])
    if arm == "ivf":
        traces["id_io32"], id_answer = measure_payload(
            root, previous, layout, arm, queries, warm, fixed, PAYLOAD_QUERIES, fast, repeats=3)
        assert np.array_equal(id_answer, answers[PAYLOAD_QUERIES])
    np.savez(out / f"{arm}-trace.npz", **traces,
             **{f"search{chunk}": duration for chunk, duration in search.items()})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("layout", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    queries = np.load(a.previous / "query.npy")
    truth = np.load(a.previous / "truth.npy")
    assert len(queries) == 4096
    warm = np.resize(np.load(a.root / "data/query.npy")[:128], (len(queries), DIM))
    fast = media_model(a.previous / "hbf_read.so")
    with (a.root / "hbf-gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = []
        for arm in ARMS:
            rows.extend(run_arm(a.root, a.previous, a.layout, a.out, arm, queries, warm, truth, fast))
    (a.out / "comparison.json").write_text(json.dumps(rows, indent=2) + "\n")
    with (a.out / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

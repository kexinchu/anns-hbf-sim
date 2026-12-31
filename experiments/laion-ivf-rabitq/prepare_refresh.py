"""Freeze physical candidate page dependencies and measure CUDA service for open-arrival replay."""
import argparse
import fcntl
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from graph_hbf_ab import Endpoint, Media, ivf_file_arrays
from run import recall


def prepare(root, out, top_k=16):
    prev = root / "graph-v1"
    queries, truth = [np.load(prev / f"{name}.npy") for name in ("query", "truth")]
    lib = root / "ivf-precision-v1/int8-dp4a/native.so"
    dummy = Media(None, out)
    if top_k == 16:
        with np.load(root / "refresh-opportunity/candidate-trace.npz") as trace:
            ids = trace["ids"][:, :16].copy()
            dists = trace["exact"][:, :16]
    else:
        from rolling_bench import exact_scores
        ep = Endpoint(root, prev, "ivf", 32, 40, 28, lib, candidates=top_k)
        try:
            ids = np.concatenate([ep.batch(x, dummy, True)[0] for x in np.split(queries, 128)])
            dists = exact_scores(np.load(root / "data/base.npy", mmap_mode="r"), queries, ids)
        finally:
            ep.close()
        np.save(out / "fixed-ids.npy", ids)
    top = np.take_along_axis(ids, np.lexsort((ids, dists), axis=1)[:, :10], axis=1)
    slots = np.load(root / "layout-v1/slot-by-id.npy")[ids]
    sizes, _, _, centers, *_ = ivf_file_arrays(root / "data/ivf1024-rabitq7.bin")
    sizes = sizes.astype("i8")
    ends = np.cumsum(sizes)
    lists = np.searchsorted(ends, slots, side="right")
    c = centers.astype("f8")
    c -= np.average(c, axis=0, weights=sizes)
    _, axis = eigh((c * sizes[:, None]).T @ c, subset_by_index=[511, 511])
    order = np.argsort(c @ axis[:, 0], kind="stable")
    cut = 1 + np.argmin(np.abs(np.cumsum(sizes[order]) - sizes.sum() / 2))
    die = np.zeros(len(sizes), dtype=int)
    die[order[cut:]] = 1
    base = np.zeros_like(sizes)
    for d in (0, 1):
        mask = die == d
        assert sizes[mask].sum() <= 524288
        base[mask] = np.cumsum(sizes[mask]) - sizes[mask]
    local = slots - (ends - sizes)[lists] + base[lists]
    for name, pages in [("stripe", slots // 2), ("pca", 2 * (local // 2) + die[lists])]:
        pages.astype("<i4").tofile(out / f"{name}.bin")
    np.save(out / "top10.npy", top)
    for b in (1, 2, 4, 8, 16, 32):
        ep = Endpoint(root, prev, "ivf", b, 40, 28, lib, candidates=top_k)
        samples = []
        try:
            for rep in range(132):
                i = ((rep * 31) % (len(ids) // b)) * b
                ep.upload(queries[i:i+b], dummy)
                ep.hids[:] = ids[i:i+b]
                answer, ps, _, _ = ep.rerank_group(0, dummy)
                assert np.array_equal(answer, top[i:i+b])
                if rep >= 4:
                    samples.append(ps / 1000)
        finally:
            ep.close()
        np.savetxt(out / f"rerank{b}.ns", samples, fmt="%.0f")
    ep = Endpoint(root, prev, "ivf", 32, 40, 28, lib, candidates=64 if top_k==16 else top_k)
    try:
        ep.batch(queries[:32], dummy, True)
        samples = []
        for chunk in np.array_split(queries, len(ids)//32):
            samples.append((ep.upload(chunk, dummy) + ep.select(dummy)) / 1000)
    finally:
        ep.close()
    np.savetxt(out / "search.ns", samples, fmt="%.0f")
    print("frozen exact Recall@10", recall(top, truth), "mean search ns", np.mean(samples))

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--top", type=int, choices=(16, 256), default=16)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.root / "hbf-gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare(a.root, a.out, a.top)

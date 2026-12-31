"""Isolate RaBitQ code width with fixed IVF cells and rotation."""
import argparse
import csv
import ctypes
import fcntl
import json
from pathlib import Path

import cupy as cp
import numpy as np

from graph_hbf_ab import Endpoint, Media, PAGES, ivf_file_arrays, media_model
from run import DIM, recall

BITS = (7, 5, 4, 3, 1)
PROBES = (16, 24, 32, 40, 48, 64, 96, 128)


def index_file(out, bits):
    return out / f"ivf-frozen-rabitq{bits}.bin"


def assignments_from_cells(sizes, ids):
    labels = np.empty(len(ids), dtype="u4")
    labels[ids] = np.repeat(np.arange(len(sizes), dtype="u4"), sizes.astype("i8"))
    return labels


def recode(root, out):
    lib = ctypes.CDLL(str((out / "recode_ivf.so").resolve()))
    ptr = ctypes.c_void_p
    lib.ivf_recode.argtypes = [ptr, ptr, ptr, ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p]
    lib.ivf_recode.restype = ctypes.c_int
    lib.ivf_recode_error.restype = ctypes.c_char_p
    source = root / "data/ivf1024-rabitq7.bin"
    sizes, ids, rotation, centers, *_ = ivf_file_arrays(source)
    labels = assignments_from_cells(sizes, ids)
    base = cp.asarray(np.load(root / "data/base.npy", mmap_mode="r"))
    gcenter = cp.asarray((centers.astype("f8") @ rotation.T.astype("f8")).astype("f4"))
    glabel = cp.asarray(labels)
    cp.cuda.Stream.null.synchronize()
    for bits in BITS:
        dst = index_file(out, bits)
        tmp = dst.with_suffix(".partial")
        status = lib.ivf_recode(base.data.ptr, gcenter.data.ptr, glabel.data.ptr, bits,
                                bytes(source), bytes(tmp))
        if status:
            raise RuntimeError(lib.ivf_recode_error().decode())
        tmp.replace(dst)
        next_sizes, next_ids, next_rotation, next_centers, *_ = ivf_file_arrays(dst)
        assert np.array_equal(sizes, next_sizes)
        assert np.array_equal(rotation, next_rotation)
        assert np.array_equal(labels, assignments_from_cells(next_sizes, next_ids))
        if bits == BITS[0]:
            reference_centers = next_centers.copy()
            assert np.max(np.abs(centers - next_centers)) < 1e-3
        else:
            assert np.array_equal(reference_centers, next_centers)
        print(f"Re-encoded {bits} bits with frozen clusters and rotation", flush=True)


def measure(ep, dummy, queries, truth, repeats):
    candidates = []
    samples = []
    for rep in range(repeats):
        elapsed = []
        for first in range(0, len(queries), ep.b):
            elapsed.append(ep.upload(queries[first:first + ep.b], dummy) + ep.select(dummy))
            if rep == 0:
                candidates.append(ep.hids.copy())
        samples.append(elapsed)
    ids = np.concatenate(candidates)
    times = np.median(samples, axis=0)
    return ids, dict(search_p50_ms=float(np.median(times) / 1e9),
                     search_mean_ms=float(times.mean() / 1e9),
                     candidate_only_qps=float(1e12 * len(queries) / times.sum()),
                     recall_at_10=recall(ids, truth))


def check_rerank(ep, q, ids, truth, media, dummy):
    measurements, top10 = [], []
    media.fast.reset(True)
    for start in range(0, len(q), ep.b):
        ep.upload(q[start:start + ep.b], dummy)
        ep.hids[:] = ids[start:start + ep.b]
        media.begin()
        answer, gpu, hbf, _ = ep.rerank(media)
        measurements.append((gpu, hbf, media.requests))
        top10.append(answer)
    hit = recall(np.concatenate(top10), truth)
    assert hit == recall(ids, truth)
    gpu, hbf, pages = np.sum(measurements, axis=0)
    return dict(exact_rerank_recall_at_10=hit, hbf_pages_per_query=float(pages / len(q)),
                hbf_mean_ms=float(hbf / len(measurements) / 1e9),
                rerank_mean_ms=float(gpu / len(measurements) / 1e9))


def experiment(root, previous, layout, out):
    queries, truth = [np.load(previous / f"{x}.npy") for x in ("query", "truth")]
    warm = np.load(root / "data/query.npy")[:128]
    calibration = slice(128, 384)
    cq = np.load(root / "data/query.npy")[calibration]
    ct = np.load(root / "data/truth.npy")[calibration]
    slots = np.load(layout / "slot-by-id.npy")
    base = np.load(layout / "base-cluster.npy", mmap_mode="r").reshape(PAGES, 2, DIM)
    library = out / "cached/native.so"
    dummy = Media(None, out)
    model = media_model(previous / "hbf_read.so")
    rows, grid, selected = [], [], {}
    floor = None
    for bits in BITS:
        path = index_file(out, bits)
        ep = Endpoint(root, previous, "ivf", 128, 40, 0, library, path)
        try:
            ep.batch(warm, dummy, True)
            per_bit = []
            for p in PROBES:
                ep.probes = p
                _, result = measure(ep, dummy, cq, ct, 3)
                per_bit.append(dict(bits=bits, probes=p, **result))
            if bits == 7:
                anchor = next(row for row in per_bit if row["probes"] == 40)
                floor = anchor["recall_at_10"] - 0.002
            qualified = [row for row in per_bit if row["recall_at_10"] >= floor]
            best = min(qualified, key=lambda r: r["search_mean_ms"]) if qualified else max(
                per_bit, key=lambda r: (r["recall_at_10"], r["candidate_only_qps"]))
            selected[bits] = dict(probes=best["probes"], qualified=bool(qualified))
            grid.extend(per_bit)
        finally:
            ep.close()
        for batch in (1, 128, 256):
            ep = Endpoint(root, previous, "ivf", batch, 40, 0, library, path)
            ep.base, ep.physical_slots = base, slots
            try:
                ep.batch(np.resize(warm, (batch, DIM)), dummy, True)
                for p in sorted({40, selected[bits]["probes"]}):
                    ep.probes = p
                    ids, result = measure(ep, dummy, queries, truth, 1 if batch == 1 else 3)
                    if batch == 128:
                        result.update(check_rerank(
                            ep, queries, ids, truth, Media(None, out, fast=model), dummy))
                    rows.append(dict(bits=bits, probes=p, batch=batch, cache_device=True,
                                     index_bytes=path.stat().st_size, **result))
                    print(json.dumps(rows[-1]), flush=True)
            finally:
                ep.close()
    ep = Endpoint(root, previous, "ivf", 1, 40, 0, previous / "native256.so", index_file(out, 7))
    try:
        ep.batch(warm[:1], dummy, True)
        _, baseline = measure(ep, dummy, queries, truth, 1)
        rows.append(dict(bits=7, probes=40, batch=1, cache_device=False,
                         index_bytes=index_file(out, 7).stat().st_size, **baseline))
        print(json.dumps(rows[-1]), flush=True)
    finally:
        ep.close()
    (out / "calibration.json").write_text(json.dumps(dict(floor=floor, choices=selected, grid=grid),
                                                      indent=2) + "\n")
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (out / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("layout", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("action", choices=["recode", "measure"])
    a = p.parse_args()
    with (a.root / "hbf-gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if a.action == "recode":
            recode(a.root, a.out)
        else:
            experiment(a.root, a.previous, a.layout, a.out)


if __name__ == "__main__":
    main()

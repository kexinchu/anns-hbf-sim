"""Compare GPU-resident compressed navigation and a common HBF rerank."""
import argparse
from contextlib import contextmanager
import ctypes
import fcntl
import json
from pathlib import Path
from time import perf_counter, perf_counter_ns

import cupy as cp
import numpy as np

from hbf_bench import pinned, validate_candidates
from rolling_bench import BATCH, CANDIDATES, exact_scores, exact_top, run_case
from run import DIM, check, native, recall

CALIBRATION = slice(128, 384)
HOLDOUT = slice(384, 1024)


def write_json(path, result):
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


def select(out, calibration, target):
    rows = calibration["sweep"]
    qualified = [r for r in rows if r["recall_at_10"] >= target]
    if qualified:
        chosen = min(qualified, key=lambda r: r["mean_search_us"])
    else:
        chosen = min(rows, key=lambda r: (-r["recall_at_10"], r["mean_search_us"]))
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "calibration.json", dict(
        calibration, target_recall_at_10=target, qualified=bool(qualified), selected=chosen))


def build_graph(root, path, pq_dim, degree):
    import cuvs
    from cuvs.neighbors import cagra

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    base = np.load(root / "data/base.npy", mmap_mode="r")
    x = cp.asarray(base)
    cp.cuda.runtime.deviceSynchronize()
    compression = cagra.CompressionParams(
        pq_bits=8, pq_dim=pq_dim, vq_n_centers=4096, kmeans_n_iters=20,
        vq_kmeans_trainset_fraction=0.02, pq_kmeans_trainset_fraction=0.02,
    )
    params = cagra.IndexParams(
        metric="sqeuclidean", graph_degree=degree, intermediate_graph_degree=2 * degree,
        build_algo="nn_descent", compression=compression,
    )
    start = perf_counter()
    index = cagra.build(params, x)
    cp.cuda.runtime.deviceSynchronize()
    seconds = perf_counter() - start
    del x
    cp.get_default_memory_pool().free_all_blocks()
    cagra.save(str(path), index)
    write_json(path.with_suffix(".json"), {
        "rows": len(base), "dim": DIM, "graph_degree": degree, "pq_dim": pq_dim,
        "pq_bits": 8, "build_algo": "nn_descent", "build_seconds": seconds,
        "serialized_bytes": path.stat().st_size, "cuvs": cuvs.__version__,
    })


@contextmanager
def ivf_searcher(root, batch_size, candidates, stream, queries, distances, native_path):
    index_path = root / "data/ivf1024-rabitq7.bin"
    lib = native(native_path)
    handle = ctypes.c_void_p()
    check(lib, lib.ivf_open(bytes(index_path), stream.ptr, ctypes.byref(handle)))
    try:
        neighbors = cp.empty(distances.shape, "i8")

        def configure(params):
            probes = params["nprobe"]

            def search():
                check(lib, lib.ivf_search(handle, probes, batch_size, candidates, queries.data.ptr,
                                          neighbors.data.ptr, distances.data.ptr))

            return search

        yield neighbors, configure, index_path
    finally:
        stream.synchronize()
        lib.ivf_close(handle)


@contextmanager
def cagra_searcher(index_path, batch_size, candidates, stream, queries, distances):
    from cuvs.common import Resources
    from cuvs.neighbors import cagra

    index = cagra.load(str(index_path))
    resources = Resources(stream=stream.ptr)
    neighbors = cp.empty(distances.shape, "u4")

    def configure(params):
        config = cagra.SearchParams(max_queries=batch_size, **params)

        def search():
            cagra.search(config, index, queries, candidates, neighbors=neighbors,
                         distances=distances, resources=resources)

        return search

    yield neighbors, configure, index_path
    resources.sync()


def collect(root, out, arm, batch_size, candidates, index_path, target, phase, native_path):
    out.mkdir(parents=True, exist_ok=True)
    queries = np.load(root / "data/query.npy")
    truth = np.load(root / "data/truth.npy")
    base = np.load(root / "data/base.npy", mmap_mode="r")
    stream = cp.cuda.Stream.null
    gq = cp.empty((batch_size, DIM), "f4")
    qhost = pinned(gq.shape, "f4")
    distances = cp.empty((batch_size, candidates), "f4")
    free_before, device_total = cp.cuda.runtime.memGetInfo()
    if arm == "ivf":
        searcher = ivf_searcher(root, batch_size, candidates, stream, gq, distances, native_path)
        grid = [dict(nprobe=probes) for probes in (8, 16, 32, 48, 64, 96, 128, 192)]
    else:
        searcher = cagra_searcher(index_path, batch_size, candidates, stream, gq, distances)
        grid = [dict(itopk_size=itopk, search_width=width, algo=algo)
                for itopk in (32, 64, 128, 256, 512) if itopk >= candidates
                for width in (1, 2, 4) for algo in ("single_cta", "multi_cta")]

    with searcher as (neighbors, configure, path):
        stream.synchronize()
        free_loaded, _ = cp.cuda.runtime.memGetInfo()
        nhost = pinned(neighbors.shape, neighbors.dtype)

        def run(search, q, samples):
            repeats = np.empty((samples, len(q), candidates), "i8")
            elapsed = np.empty((samples, len(q) // batch_size), "i8")
            for rep in range(samples):
                for i in range(0, len(q), batch_size):
                    qhost[:] = q[i:i + batch_size]
                    start = perf_counter_ns()
                    gq.set(qhost, stream=stream)
                    search()
                    neighbors.get(out=nhost, stream=stream, blocking=True)
                    elapsed[rep, i // batch_size] = (perf_counter_ns() - start) * 1000
                    repeats[rep, i:i + batch_size] = nhost
                validate_candidates(repeats[rep], len(base))
            return repeats, elapsed

        def warm(search):
            run(search, queries[:32], 1)

        if phase == "calibrate":
            rows = []
            for config in grid:
                search = configure(config)
                warm(search)
                ids, elapsed = run(search, queries[CALIBRATION], 3)
                row_recalls = [recall(result, truth[CALIBRATION]) for result in ids]
                rows.append(dict(config=config, recall_at_10=min(row_recalls),
                                 recall_repeats=row_recalls,
                                 mean_search_us=float(np.median(elapsed, axis=0).mean() / 1e6)))
                print(json.dumps(rows[-1]), flush=True)
            select(out, dict(arm=arm, batch=batch_size, candidates=candidates, sweep=rows), target)
            return

        calibration = json.loads((out / "calibration.json").read_text())
        if calibration["batch"] != batch_size or calibration["candidates"] != candidates:
            raise ValueError("measurement and calibration shapes differ")
        search = configure(calibration["selected"]["config"])
        warm(search)
        if phase == "profile":
            count = max(32, 8 * batch_size)
            cp.cuda.profiler.start()
            cp.cuda.nvtx.RangePush(f"{arm} candidate generation B{batch_size} R{candidates}")
            try:
                run(search, queries[HOLDOUT][:count], 1)
            finally:
                cp.cuda.nvtx.RangePop()
                cp.cuda.profiler.stop()
            return
        free_warm, _ = cp.cuda.runtime.memGetInfo()
        repeats, elapsed = run(search, queries[HOLDOUT], 5)

    q, gt = queries[HOLDOUT], truth[HOLDOUT]
    ids = repeats[0]
    exact = exact_top(ids, exact_scores(base, q, ids))
    np.savez(out / "inputs.npz", ids=ids, queries=q, truth=gt, reference=exact,
             search_ps=np.median(elapsed, axis=0).astype("i8"), search_repeats_ps=elapsed,
             approx=np.zeros(ids.shape, dtype="f4"), margin=0)
    pages = np.unique(ids // 2)
    (out / "initial-pages.txt").write_text("".join(f"{p}\n" for p in pages))
    write_json(out / "search.json", {
        "arm": arm, "batch": batch_size, "candidates": candidates,
        "calibration_rows": [CALIBRATION.start, CALIBRATION.stop],
        "holdout_rows": [HOLDOUT.start, HOLDOUT.stop],
        "selected": calibration["selected"], "qualified": calibration["qualified"],
        "recall_at_10_after_exact_rerank": recall(exact, gt),
        "candidate_coverage_repeats": [recall(result, gt) for result in repeats],
        "candidate_set_changed_queries_per_repeat": np.any(
            np.sort(repeats, axis=-1) != np.sort(ids, axis=-1), axis=-1).sum(axis=1).tolist(),
        "mean_search_us": float(np.median(elapsed, axis=0).mean() / 1e6),
        "timing": "median of 5 repeats per batch, pinned query upload through candidate ID download",
        "serialized_bytes": path.stat().st_size,
        "cuda_free_memory_drop_after_load_bytes": free_before - free_loaded,
        "cuda_free_memory_drop_after_warmup_bytes": free_before - free_warm,
        "cuda_device_bytes": device_total, "unique_pages": len(pages),
        "native_library": str(native_path) if arm == "ivf" else None,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--pq-dim", type=int, default=128)
    build.add_argument("--degree", type=int, default=64)
    for phase in ("calibrate", "measure", "profile"):
        search = sub.add_parser(phase)
        search.add_argument("arm", choices=("ivf", "cagra"))
        search.add_argument("--batch", type=int, choices=(1, BATCH), default=BATCH)
        search.add_argument("--candidates", type=int, choices=(16, 32, 64), default=CANDIDATES)
        search.add_argument("--index", type=Path)
        search.add_argument("--native-library", type=Path)
        search.add_argument("--target", type=float, default=0.99)
    replay = sub.add_parser("replay")
    replay.add_argument("--binary", type=Path, required=True)
    replay.add_argument("--batch", type=int, choices=(1, BATCH), default=BATCH)
    choose = sub.add_parser("select")
    choose.add_argument("from_calibration", type=Path)
    choose.add_argument("--target", type=float, required=True)
    args = parser.parse_args()
    root, out = args.root.resolve(), args.out.resolve()
    if args.command == "replay":
        run_case(root, args.binary.resolve(), out, "bank",
                 np.load(root / "data/base.npy", mmap_mode="r"), args.batch)
        return
    if args.command == "select":
        select(out, json.loads(args.from_calibration.read_text()), args.target)
        return
    with (root / "hbf-gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.command == "build":
            build_graph(root, out, args.pq_dim, args.degree)
        else:
            collect(root, out, args.arm, args.batch, args.candidates, args.index, args.target,
                    args.command, args.native_library or root / "native.so")


if __name__ == "__main__":
    main()

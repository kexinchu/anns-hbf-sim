"""Local GPU benchmark using the pinned native IVF-RaBitQ search."""
import argparse
import ctypes as ct
from contextlib import contextmanager
import json
from pathlib import Path
from time import perf_counter

import cupy as cp
import numpy as np

ROWS, DIM, NQ = 1_000_000, 512, 1024
K = 10
HERE = Path(__file__).resolve().parent


@contextmanager
def stage(label):
    cp.cuda.nvtx.RangePush(label)
    try:
        yield
    finally:
        cp.cuda.nvtx.RangePop()


def prepare(data):
    shard = np.load(data / "img_emb_0.npy", mmap_mode="r")
    assert shard.shape == (1_000_448, DIM) and shard.dtype == np.dtype("<f2")
    with (data / "img_emb_1.prefix").open("rb") as f:
        assert np.lib.format.read_magic(f) == (1, 0)
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        assert shape == shard.shape and not fortran and dtype == shard.dtype
        q = np.fromfile(f, dtype=dtype, count=NQ * DIM).reshape(NQ, DIM).astype("f4")
    assert np.isfinite(q).all()
    base = np.lib.format.open_memmap(data / "base.partial.npy", mode="w+",
                                    dtype="f4", shape=(ROWS, DIM))
    for i in range(0, ROWS, 32768):
        x = shard[i:min(i + 32768, ROWS)]
        assert np.isfinite(x).all()
        base[i:i + len(x)] = x
    base.flush()
    del base
    (data / "base.partial.npy").rename(data / "base.npy")
    np.save(data / "query.npy", q)


def ground_truth(base, q):
    """Exhaustive L2 scan, with a float64 rerank of the best 32."""
    x = cp.asarray(base)
    norms = cp.einsum("ij,ij->i", x, x)
    out = []
    for start in range(0, len(q), 32):
        host_q = q[start:start + 32]
        gq = cp.asarray(host_q)
        # The omitted squared-query norm is constant within each row.
        dist = norms[None, :] - 2 * (gq @ x.T)
        ids = cp.argpartition(dist, 31, axis=1)[:, :32].get()
        delta = base[ids].astype("f8") - host_q[:, None, :]
        score = np.einsum("qrd,qrd->qr", delta, delta)
        order = np.lexsort((ids, score))[:, :K]
        out.append(np.take_along_axis(ids, order, axis=1))
    return np.concatenate(out)


def native(path):
    lib = ct.CDLL(str(path))
    ptr, int64 = ct.c_void_p, ct.c_int64
    lib.ivf_error.restype = ct.c_char_p
    lib.ivf_build.argtypes = [ptr, int64, ct.c_int, ct.c_char_p]
    lib.ivf_open.argtypes = [ct.c_char_p, ptr, ct.POINTER(ptr)]
    lib.ivf_search.argtypes = [ptr, ct.c_int, int64, int64, ptr, ptr, ptr]
    lib.ivf_close.argtypes = [ptr]
    lib.ivf_close.restype = None
    return lib


def check(lib, status):
    if status:
        raise RuntimeError(lib.ivf_error().decode())


def recall(ids, truth):
    return float((ids[:, :, None] == truth[:, None, :]).any(axis=1).sum() / truth.size)


def bench(lib, a, base, q, truth, index, out_dir):
    stream = cp.cuda.Stream.null
    handle = ct.c_void_p()
    check(lib, lib.ivf_open(bytes(index), stream.ptr, ct.byref(handle)))
    try:
        with stream:
            corpus = cp.asarray(base)
            raw = cp.RawModule(code=(HERE / "rerank.cu").read_text())
            l2 = raw.get_function("candidate_l2")
            top10 = raw.get_function("candidate_top10")
            gq = cp.empty((a.batch, DIM), dtype="f4")
            ids = cp.empty((a.batch, a.candidates), dtype="i8")
            approximate = cp.empty(ids.shape, dtype="f4")
            exact = cp.empty_like(approximate)
            answers = cp.empty((a.batch, K), dtype="i8")
            # A short warm-up uses disjoint queries from the same source shard.
            q_eval, gt_eval = q[128:a.queries], truth[128:a.queries]
            candidate_rows, candidate_scores, answer_rows, exact_us = [], [], [], []

            def batch(host_q, instrument=False):
                b = len(host_q)
                with stage("query H2D"):
                    gq[:b].set(host_q, stream=stream)
                with stage("IVF RaBitQ search"):
                    check(lib, lib.ivf_search(handle, a.probes, b, a.candidates,
                                              gq.data.ptr, ids.data.ptr, approximate.data.ptr))
                if instrument:
                    start = cp.cuda.Event()
                    stop = cp.cuda.Event()
                    start.record(stream)
                with stage("FP32 L2 rerank"):
                    l2(((a.candidates + 7) // 8, b), (256,),
                       (corpus, gq, ids, exact, np.int32(a.candidates), np.int32(len(base))))
                    top10((b,), (a.candidates,), (ids, exact, answers, np.int32(a.candidates)))
                if instrument:
                    stop.record(stream)
                with stage("top10 D2H and synchronize"):
                    result = answers[:b].get(stream=stream)
                if instrument:
                    exact_us.append(cp.cuda.get_elapsed_time(start, stop) * 1000)
                    candidate_rows.append(ids[:b].get(stream=stream))
                    candidate_scores.append(approximate[:b].get(stream=stream))
                    answer_rows.append(result)
                return result

            for i in range(0, 128, a.batch):
                batch(q[i:min(i + a.batch, 128)])
            for rep in range(a.repeats):
                output = []
                begin = perf_counter()
                with stage("measured search sweep"):
                    for i in range(0, len(q_eval), a.batch):
                        output.append(batch(q_eval[i:i + a.batch]))
                seconds = perf_counter() - begin
                result = np.concatenate(output)
                assert ((result >= 0) & (result < len(base))).all()
                print(json.dumps(dict(batch=a.batch, nprobe=a.probes, candidates=a.candidates,
                                      repeats_index=rep, queries=len(result), seconds=seconds,
                                      qps=len(result) / seconds, recall_at_10=recall(result, gt_eval))),
                      flush=True)
            if not a.profile:
                with stage("diagnostic search sweep"):
                    for i in range(0, len(q_eval), a.batch):
                        batch(q_eval[i:i + a.batch], instrument=True)
                ranked, result = np.concatenate(candidate_rows), np.concatenate(answer_rows)
                np.savez(out_dir / f"b{a.batch}-p{a.probes}-r{a.candidates}.npz",
                         candidates=ranked, scores=np.concatenate(candidate_scores),
                         timed_result=np.concatenate(output), result=result, rerank_us=exact_us)
                assert ((ranked >= 0) & (ranked < len(base))).all()
                assert (np.diff(np.sort(ranked, axis=1), axis=1) > 0).all()
                print(json.dumps(dict(candidate_recall_at_10=recall(ranked, gt_eval),
                                      quantized_top10_recall=recall(ranked[:, :K], gt_eval),
                                      rerank_median_us=float(np.median(exact_us)))), flush=True)
                last_timed = np.sort(np.concatenate(output), axis=1)
                changed = int(np.any(np.sort(result, axis=1) != last_timed, axis=1).sum())
                # Independent float64 reference on all candidate sets.
                for i in range(0, len(ranked), 32):
                    group = ranked[i:i + 32]
                    delta = base[group].astype("f8") - q_eval[i:i + len(group), None, :]
                    dist = np.einsum("qrd,qrd->qr", delta, delta)
                    expected = np.take_along_axis(group, np.lexsort((group, dist))[:, :K], axis=1)
                    assert np.array_equal(np.sort(expected, axis=1),
                                          np.sort(result[i:i + len(group)], axis=1))
                print(json.dumps(dict(fp64_rerank_match=True,
                                      query_top10_changes_vs_last_timed=changed)), flush=True)
    finally:
        stream.synchronize()
        lib.ivf_close(handle)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("mode", choices=["prepare", "truth", "build", "bench"])
    p.add_argument("--batch", type=int, choices=[1, 32, 128], default=32)
    p.add_argument("--probes", type=int, default=64)
    p.add_argument("--candidates", type=int, choices=[32, 64, 128, 256], default=128)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--queries", type=int, default=NQ)
    p.add_argument("--bits", type=int, default=7)
    p.add_argument("--profile", action="store_true")
    a = p.parse_args()
    root = a.root.resolve()
    path = root / "data"
    if a.mode == "prepare":
        prepare(path)
        return
    base = np.load(path / "base.npy", mmap_mode="r", allow_pickle=False)
    q = np.load(path / "query.npy", allow_pickle=False)
    cp.cuda.set_allocator(cp.cuda.MemoryPool().malloc)
    if a.mode == "truth":
        with stage("exhaustive ground truth"):
            np.save(path / "truth.npy", ground_truth(base, q))
        return
    lib = native(root / "native.so")
    index = path / f"ivf1024-rabitq{a.bits}.bin"
    if a.mode == "build":
        partial = index.with_suffix(".partial")
        with stage("train and build IVF RaBitQ"):
            device_base = cp.asarray(base)
            check(lib, lib.ivf_build(device_base.data.ptr, len(base), a.bits, bytes(partial)))
        partial.rename(index)
        return
    if not 128 < a.queries <= len(q):
        p.error("--queries must be greater than 128 and at most 1024")
    bench(lib, a, base, q, np.load(path / "truth.npy"), index, root)


if __name__ == "__main__":
    main()

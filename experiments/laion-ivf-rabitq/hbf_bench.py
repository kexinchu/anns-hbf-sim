"""Closed-loop IVF-RaBitQ with EventLab-gated, batch-staged GPU reranking."""
import argparse
from contextlib import contextmanager
import ctypes as ct
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
from time import perf_counter_ns

import cupy as cp
import numpy as np

from run import DIM, HERE, K, NQ, ROWS, check, native, recall, stage

PAGE_BYTES = 4096
VECTORS_PER_PAGE = PAGE_BYTES // (DIM * np.dtype("f4").itemsize)
FRAMES = 8
PROBES = 64


def validate_candidates(ids, n):
    if not ((ids >= 0) & (ids < n)).all():
        raise ValueError("out-of-range candidate ID")
    if (np.diff(np.sort(ids, axis=1), axis=1) == 0).any():
        raise ValueError("duplicate candidate ID")


class Media:
    def __init__(self, proc, backing, trace):
        self.proc = proc
        self.backing = backing
        self.trace = trace
        self.now_ps = 0

    def fetch(self, ids, packed, batch):
        first = self.now_ps
        # Preserve first-touch order while retaining an offset for every candidate.
        unique, first_indices, inverse = np.unique(
            ids.ravel() // VECTORS_PER_PAGE, return_index=True, return_inverse=True)
        order = np.argsort(first_indices)
        pages = unique[order]
        offsets = (np.argsort(order)[inverse] * VECTORS_PER_PAGE
                   + ids.ravel() % VECTORS_PER_PAGE).reshape(ids.shape)
        waves = 0
        for i in range(0, len(pages), FRAMES):
            requested = pages[i:i + FRAMES]
            self.proc.stdin.write(" ".join(map(str, requested)) + "\n")
            self.proc.stdin.flush()
            receipt = self.proc.stdout.readline().split()
            if len(receipt) != 3 or receipt[0] != "DONE":
                raise RuntimeError(f"missing or invalid media receipt: {receipt}")
            completed_at, count = map(int, receipt[1:])
            if count != len(requested) or completed_at <= self.now_ps:
                raise RuntimeError(f"invalid completion count or tick: {receipt}")
            self.now_ps = completed_at
            # The backing store is exposed to staging only after a matching receipt.
            packed[i:i + count] = self.backing[requested]
            self.trace.write(json.dumps(dict(batch=batch, wave=waves, pages=requested.tolist(),
                                             completion_ps=completed_at)) + "\n")
            waves += 1
        return offsets, len(pages), waves, self.now_ps - first


@contextmanager
def media_process(binary, n_pages, image, directory):
    with (directory / "media.stderr").open("w") as err:
        args = [str(binary), str(n_pages), str(FRAMES), "--init-pages", str(image)]
        proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=err, text=True)
        try:
            expected = f"READY {n_pages} {FRAMES}"
            if proc.stdout.readline().strip() != expected:
                raise RuntimeError(f"media initialization failed: see {err.name}")
            yield proc
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.stdin.close()
            if proc.stdout.read() or proc.wait(timeout=30):
                raise RuntimeError(f"media drain failed: see {err.name}")
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=30)
            proc.stdout.close()
            if not proc.stdin.closed:
                proc.stdin.close()


def pinned(shape, dtype):
    dtype = np.dtype(dtype)
    buf = cp.cuda.alloc_pinned_memory(int(np.prod(shape)) * dtype.itemsize)
    return np.ndarray(shape, dtype=dtype, buffer=buf)


def endpoint(lib, index, proc, base, queries, truth, batch_size, candidates, directory):
    stream = cp.cuda.Stream.null
    handle = ct.c_void_p()
    cp.cuda.runtime.deviceSynchronize()
    free_before, total = cp.cuda.runtime.memGetInfo()
    check(lib, lib.ivf_open(bytes(index), stream.ptr, ct.byref(handle)))
    try:
        return run_queries(lib, handle, stream, proc, base, queries, truth, batch_size,
                           candidates, directory, free_before, total)
    finally:
        stream.synchronize()
        lib.ivf_close(handle)
        cp.get_default_memory_pool().free_all_blocks()


def run_queries(lib, handle, stream, proc, base, queries, truth, b, r, directory,
                free_before, total):
    # Bounded GPU staging holds only the fetched pages belonging to the current batch.
    page_shape = (b * r, VECTORS_PER_PAGE, DIM)
    packed = pinned(page_shape, "f4")
    q_host = pinned((b, DIM), "f4")
    ids_host = pinned((b, r), "i8")
    offsets_host = pinned((b, r), "i8")
    result_host = pinned((b, K), "i8")
    gq, ids = cp.empty(q_host.shape, "f4"), cp.empty(ids_host.shape, "i8")
    offsets = cp.empty_like(ids)
    scores, approx = cp.empty(ids.shape, "f4"), cp.empty(ids.shape, "f4")
    result = cp.empty(result_host.shape, "i8")
    data = cp.empty(page_shape, "f4")

    raw = cp.RawModule(code=(HERE / "rerank.cu").read_text())
    l2 = raw.get_function("candidate_l2")
    top10 = raw.get_function("candidate_top10")
    rerank_start, rerank_end = cp.cuda.Event(), cp.cuda.Event()

    def search(q):
        q_host[:] = q
        start = perf_counter_ns()
        with stage("GPU IVF query to host candidate IDs"):
            gq.set(q_host, stream=stream)
            check(lib, lib.ivf_search(handle, PROBES, b, r, gq.data.ptr,
                                      ids.data.ptr, approx.data.ptr))
            ids.get(out=ids_host, stream=stream, blocking=True)
        return (perf_counter_ns() - start) * 1000

    def stage_payload(page_count):
        start = perf_counter_ns()
        with stage("PCIe payload proxy"):
            data[:page_count].set(packed[:page_count], stream=stream)
            offsets.set(offsets_host, stream=stream)
            stream.synchronize()
        return (perf_counter_ns() - start) * 1000

    def rerank(page_count):
        start = perf_counter_ns()
        with stage("GPU FP32 rerank and top10 return"):
            rerank_start.record(stream)
            l2(((r + 7) // 8, b), (256,),
               (data, gq, offsets, scores, np.int32(r),
                np.int32(page_count * VECTORS_PER_PAGE)))
            top10((b,), (r,), (ids, scores, result, np.int32(r)))
            rerank_end.record(stream)
            result.get(out=result_host, stream=stream, blocking=True)
        return (perf_counter_ns() - start) * 1000, round(
            cp.cuda.get_elapsed_time(rerank_start, rerank_end) * 1e9)

    # Warm GPU dispatch, buffers and kernels using separate queries. The media cache is untouched.
    for _ in range(3):
        search(queries[:b])
        packed[0].fill(0)
        offsets_host.fill(0)
        stage_payload(1)
        rerank(1)

    free_ready, _ = cp.cuda.runtime.memGetInfo()
    read_backing = base.reshape(-1, VECTORS_PER_PAGE, DIM)
    batch_reports, candidate_sets, answers = [], [], []
    chain_ps = 0
    with (directory / "media-waves.jsonl").open("w") as trace:
        media = Media(proc, read_backing, trace)
        for batch, i in enumerate(range(128, len(queries), b)):
            with stage("HBF backed IVF query batch"):
                search_ps = search(queries[i:i + b])
                validate_candidates(ids_host, len(base))
                with stage("wait for EventLab and stage returned pages"):
                    mapping, pages, waves, fetch_ps = media.fetch(ids_host, packed, batch)
                offsets_host[:] = mapping
                proxy_ps = stage_payload(pages)
                rerank_ps, rerank_gpu_ps = rerank(pages)
            search_done = chain_ps + search_ps
            ready = search_done + fetch_ps
            done = ready + rerank_ps
            batch_reports.append(dict(batch=batch, query_start=i, query_count=b,
                                      search_start_ps=chain_ps, search_done_ps=search_done,
                                      rerank_start_ps=ready, top10_return_ps=done,
                                      fetch_ps=fetch_ps, rerank_gpu_ps=rerank_gpu_ps,
                                      pcie_payload_proxy_ps=proxy_ps, pages=pages, waves=waves,
                                      page_bytes=pages * PAGE_BYTES))
            chain_ps = done
            candidate_sets.append(ids_host.copy())
            answers.append(result_host.copy())
            print(f"R{r} batch {batch + 1}: {pages} pages, {fetch_ps / 1e9:.3f} ms media",
                  flush=True)

    ranked, found = np.concatenate(candidate_sets), np.concatenate(answers)
    for i in range(0, len(ranked), 32):
        ids_cpu = ranked[i:i + 32]
        delta = base[ids_cpu].astype("f8") - queries[128 + i:128 + i + len(ids_cpu), None, :]
        score = np.einsum("qrd,qrd->qr", delta, delta)
        expected = np.take_along_axis(ids_cpu, np.lexsort((ids_cpu, score))[:, :K], axis=1)
        if not np.array_equal(np.sort(found[i:i + len(ids_cpu)], axis=1),
                              np.sort(expected, axis=1)):
            raise RuntimeError(f"staged GPU result disagrees with FP64 oracle at query {128+i}")
    np.savez(directory / "answers.npz", candidates=ranked, result=found)
    return dict(batches=batch_reports, queries=len(found), recall_at_10=recall(found, truth[128:len(queries)]),
                fp64_rerank_match=True, device_page_staging_bytes=data.nbytes,
                device_free_before_index_bytes=free_before, device_free_ready_bytes=free_ready,
                device_total_bytes=total)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("binary", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("candidates", type=int, choices=[32, 64])
    p.add_argument("--batch", type=int, choices=[32, 128], default=128)
    p.add_argument("--batches", type=int)
    a = p.parse_args()
    batches = a.batches if a.batches is not None else (NQ - 128) // a.batch
    if not 0 < batches <= (NQ - 128) // a.batch:
        p.error("batches outside the evaluation cohort")
    root, binary, directory = a.root.resolve(), a.binary.resolve(), a.out.resolve()
    path = root / "data"
    base = np.load(path / "base.npy", mmap_mode="r", allow_pickle=False)
    q = np.load(path / "query.npy", allow_pickle=False)
    truth = np.load(path / "truth.npy", allow_pickle=False)
    assert base.shape == (ROWS, DIM) and base.dtype == np.dtype("f4") and base.flags.c_contiguous
    assert q.shape == (NQ, DIM) and truth.shape == (NQ, K)
    index = path / "ivf1024-rabitq7.bin"
    lib = native(root / "native.so")
    directory.mkdir(parents=True, exist_ok=False)
    n_pages = len(base) // VECTORS_PER_PAGE
    image = directory / "initial-pages.txt"
    with image.open("x") as f:
        f.writelines(f"{i}\n" for i in range(n_pages))
    start = perf_counter_ns()
    with media_process(binary, n_pages, image, directory) as proc:
        # Independent media initialization can overlap across arms, but GPU measurements cannot.
        with (root / "hbf-gpu.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            result = endpoint(lib, index, proc, base, q[:128 + batches * a.batch],
                              truth, a.batch, a.candidates, directory)
    finished = perf_counter_ns()
    rows = result["batches"]
    modeled_ps = rows[-1]["top10_return_ps"]
    payload_proxy_ps = sum(x["pcie_payload_proxy_ps"] for x in rows)
    result.update(batch=a.batch, candidates_per_query=a.candidates, nprobe=PROBES,
                  frames=FRAMES, raw_base_on_gpu=False, initialized_pages=n_pages,
                  qps=result["queries"] * 1e12 / modeled_ps,
                  qps_with_extra_pcie_payload_proxy=result["queries"] * 1e12 / (modeled_ps + payload_proxy_ps),
                  harness_wall_s=(finished - start) / 1e9,
                  hardware_calibrated=False, index_sha256=digest(index), simulator_sha256=digest(binary),
                  clock="serial measured search endpoint + modeled HBF/HBM page service + measured GPU rerank endpoint",
                  policy="cold start, no batch overlap, 8-page waves, page dedup only within each batch, full GPU rerank after page drain")
    (directory / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k:v for k,v in result.items() if k != "batches"}), flush=True)


if __name__ == "__main__":
    main()

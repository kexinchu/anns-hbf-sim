"""Capture a partially ordered page-miss trace of the verified BIGANN CUDA graph."""
import argparse
import ctypes as ct
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench


def capture(work, lib, mode, ids, base, queries, scrub, sink):
    sets, n = work.sets, ids.size
    pages = torch.empty((sets,n), device="cuda", dtype=torch.int32)
    ticks = torch.empty_like(pages, dtype=torch.int64)
    ends = torch.empty(sets, device="cuda", dtype=torch.int64)
    markers = torch.empty(2, device="cuda", dtype=torch.int64)
    grouped = mode == "grouped"
    keys = work.sorted_keys if grouped else work.keys
    def launch():
        stream = torch.cuda.current_stream().cuda_stream
        if lib.stamp(stream, markers.data_ptr()):
            raise RuntimeError("start stamp failed")
        work.translate()
        status = lib.profile_pages(stream, work.source, work.queries.data_ptr(), work.ids.data_ptr(),
            keys.data_ptr(), work.order.data_ptr(), work.nq, work.width, sets, work.k, grouped,
            work.dist.data_ptr(), work.fills.data_ptr(), work.probes.data_ptr(), work.top.data_ptr(),
            pages.data_ptr(), ticks.data_ptr(), ends.data_ptr())
        if status or lib.stamp(stream, markers[1:].data_ptr()):
            raise RuntimeError("profile launch failed")
    launch()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    seq = ids.ravel() // 8
    if grouped:
        seq = np.unique(seq)
    streams = []
    for s in range(sets):
        ordered = seq[seq % sets == s]
        streams.append(ordered[np.r_[True, np.diff(ordered) != 0]] if len(ordered) else ordered)
    oracle_d, oracle_top, probes, fills, _ = bench.reference(base, queries, ids, ids, sets)
    samples = [[] for _ in range(sets)]
    elapsed = []
    for _ in range(9):
        torch.sum(scrub, dim=0, out=sink)
        graph.replay()
        start, end = markers.cpu().tolist()
        elapsed.append(end-start)
        stops = ends.cpu().numpy() - start
        instants = ticks.cpu().numpy() - start
        observed = pages.cpu().numpy()
        np.testing.assert_array_equal(work.dist.cpu().numpy().reshape(ids.shape), oracle_d)
        np.testing.assert_array_equal(work.top.cpu().numpy(), oracle_top)
        np.testing.assert_array_equal(work.fills.cpu().numpy(), fills[mode])
        np.testing.assert_array_equal(work.probes.cpu().numpy(), probes[mode])
        for s, requests in enumerate(streams):
            nreq = len(requests)
            np.testing.assert_array_equal(observed[s, :nreq], requests)
            times = np.r_[instants[s, :nreq], stops[s]]
            if min(times) < 0 or np.any(np.diff(times) < 0) or times[-1] > end-start:
                raise RuntimeError("noncausal device clock")
            samples[s].append(times)
    return streams, [np.median(t,axis=0) for t in samples], np.median(elapsed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("library", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--archive", type=Path, default=Path(__file__).resolve().parents[1]/"bigann-4060.json")
    p.add_argument("--base", type=Path)
    p.add_argument("--queries", type=Path)
    a = p.parse_args()
    ref = json.loads(a.archive.read_text())
    cfg = ref["parameters"]
    base = bench.read_u8bin(a.base or Path(cfg["base"]), cfg["rows"])
    qs = bench.read_u8bin(a.queries or Path(cfg["queries"]), cfg["batch"]*cfg["batches"])
    ids = bench.candidates(base, qs, cfg["width"])
    for arr, key in [(base,"base_u8_prefix_sha256"), (qs,"queries_u8_sha256"), (ids,"all_candidates_sha256")]:
        if bench.digest(arr) != ref[key]:
            raise ValueError("BIGANN input differs from CUDA archive: " + key)
    lib = ct.CDLL(str(a.library.resolve()))
    ptr = ct.c_void_p
    lib.stamp.argtypes = [ptr,ptr]
    lib.profile_pages.argtypes = [ptr]*6 + [ct.c_int]*4 + [ct.c_bool] + [ptr]*7
    a.output.mkdir(parents=True, exist_ok=True)
    scrub = torch.ones(max(64<<20, 2*torch.cuda.get_device_properties(0).L2_cache_size)//4, device="cuda")
    sink = torch.empty((),device="cuda")
    rec = ref["measured"]["device"]
    for batch in range(cfg["batches"]):
        sl = slice(batch*cfg["batch"], (batch+1)*cfg["batch"])
        q, idx = qs[sl], ids[sl]
        assert bench.digest(idx) == rec["checks"][batch]["candidates_sha256"]
        work = bench.PageBatch(lib, base, q, idx, cfg["sets"], "device")
        paired = [t for t in rec["samples_us"] if t["batch"] == batch]
        for mode in ("candidate", "grouped"):
            streams, stamps, duration = capture(work, lib, mode, idx, base, q, scrub, sink)
            assert sum(map(len,streams)) == rec["checks"][batch]["policies"][mode]["fills"]
            total = round(np.median([t[mode] for t in paired])*1e6)
            sort = round(np.median([t["sort_only"] for t in paired])*1e6) if mode == "grouped" else 0
            # Scale relative GPU service gaps, conserving the archived, uninstrumented
            # batch interval exactly for an instantaneous HBF with unconstrained credits.
            times = [np.rint(t*(total-sort)/duration).astype(np.int64) for t in stamps]
            tail = total - sort - max(t[-1] for t in times)
            lines = [f"{len(base)//8} {len(streams)} {sort} {tail} {total}"]
            for seq, t in zip(streams,times):
                pairs = " ".join(f"{page} {gap}" for page,gap in zip(seq,np.diff(t)))
                lines.append(f"{len(seq)} {t[0]} {pairs}".rstrip())
            path = a.output / f"{mode}-{batch}.txt.gz"
            path.write_bytes(gzip.compress(("\n".join(lines)+"\n").encode(),mtime=0))
    print(f"Verified archive hashes, per-set miss order, distances and ranked IDs; wrote 16 batch traces to {a.output}")


if __name__ == "__main__":
    main()

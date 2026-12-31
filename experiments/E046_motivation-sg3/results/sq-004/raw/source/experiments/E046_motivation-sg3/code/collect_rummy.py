"""Fresh E046 RUMMY samples. The caller's record.py holds the experiment GPU lock.

All nominal trials use the original GPU score and request path. B4 loops over
four probe budgets so the off-clock fixture does not need four full NVMe scans.
"""
from pathlib import Path
import json
import os
import subprocess
import sys
import time

import numpy as np
from trace_ivf import check_truth, TIER, file_sha, hits

sys.path.insert(0, str(TIER))
import rummy_frontier as native


def check_device():
    out = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                                   "--format=csv,noheader"], text=True)
    assert all(int(p) == os.getpid() for p in out.split())


def save_samples(out, bench, p, rows, metadata):
    stem = f"30m.p{p}.n1024"
    assert not (out / (stem + ".npz")).exists()
    native.OUT = out
    native.save(rows, 30, p, 1024)
    np.savez(out / f"probed_p{p}.npz", meta=np.concatenate(metadata),
             offsets=np.r_[0, np.cumsum([len(x) for x in metadata])],
             lens=bench.sizes, starts=bench.starts)


def main(out):
    t0 = time.monotonic()
    q, gt = check_truth()
    probes = [300, 365, 260, 200]
    check_device()
    sources = [TIER / name for name in ("rummy_frontier.py", "rummy_pack.py", "rummy_scan.cu")]
    (out / "inputs.json").write_text(json.dumps({
        "files": {str(x): file_sha(x) for x in sources},
        "cuda_path": os.getenv("CUDA_PATH"), "probes": probes, "warmup_batches": 4,
        "policy": "native request with interleaved budgets and off-clock file read-ahead",
    }, indent=2))
    bench = native.Benchmark(30, 450)
    assert np.array_equal(q, bench.queries) and np.array_equal(gt, bench.truth)
    cp = native.cp
    # Archive the real B4 route independently, before the first data-dependent score.
    # This also allows separate verification if a timed sample is interrupted.
    routed = {p: [] for p in probes}
    for b in range(256):
        gq = cp.asarray(q[4*b:4*b+4])
        dc = bench.norm[None, :] - 2 * ((gq @ bench.rot) @ bench.cent.T)
        for p in probes:
            routed[p].append(cp.argpartition(dc, p-1, axis=1)[:, :p].get())
    np.savez(out / "route.npz", lens=bench.sizes, starts=bench.starts,
             truth_lists=bench.label_to_list[gt],
             **{f"p{p}": np.vstack(x) for p,x in routed.items()})
    print("route archived", time.monotonic()-t0, flush=True)
    # This optional file hint changes only the Linux cache state. Every measured
    # query independently routes on the GPU and issues its own modeled reads.
    def advise(b):
        if b >= 256:
            return
        ids = np.unique(routed[365][b])
        for idx in ids:
            os.posix_fadvise(bench.raw_file.fileno(), 4096*int(bench.starts[idx]),
                             4096*int(bench.pages[idx]), os.POSIX_FADV_WILLNEED)
    for i in range(4):
        advise(i)
    for i in range(4):
        for p in probes:
            bench.request(i*4, p)
    rows = {p: [] for p in probes}
    metadata = {p: [] for p in probes}
    check_device()
    t1 = time.monotonic()
    print("warmup", t1-t0, flush=True)
    for b in range(256):
        advise(b+4)
        for p in probes:
            row = bench.request(4*b, p)
            meta = bench.meta[:row["nlists"]].get()
            assert np.all(np.diff(meta[:, 0]) > 0)
            assert ((meta[:, 1] + 3) // 4).sum() == row["pages"]
            assert np.array_equal(hits(row["answers"], gt[4*b:4*b+4]), row["hits"])
            assert np.all(row["hits"] <= row["eligible"])
            assert np.array_equal(bench.starts[np.unique(routed[p][b])]*4, meta[:, 0])
            rows[p].append(row)
            metadata[p].append(meta)
        if b % 8 == 7:
            # Immutable checkpoints of complete B4s only. Keep interrupted data
            # separate from the successful full-sample request files.
            partial = out / f"checkpoint-{b+1:03d}.npz"
            fields = {}
            for p in probes:
                chunk = rows[p][-8:]
                for key in ("answers", "hits", "eligible", "pre_ms", "post_ms", "pages"):
                    fields[f"p{p}_{key}"] = np.array([item[key] for item in chunk])
                for key in ("compute_ms", "io_ms"):
                    fields[f"p{p}_{key}"] = np.concatenate([item[key] for item in chunk])
                fields[f"p{p}_group_counts"] = np.array([len(r["compute_ms"]) for r in chunk])
            np.savez(partial, **fields)
            now = time.monotonic()
            print("batches", b + 1, "elapsed", round(now-t0, 2),
                  "forecast", round((now-t1)*256/(b+1)+t1-t0, 2), flush=True)
            check_device()
    for p in probes:
        save_samples(out, bench, p, rows[p], metadata[p])
    check_device()
    print("elapsed", time.monotonic()-t0, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

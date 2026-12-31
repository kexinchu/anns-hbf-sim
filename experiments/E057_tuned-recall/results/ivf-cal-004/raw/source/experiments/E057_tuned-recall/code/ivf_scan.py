"""Recover per-query cold-page ownership for the eight non-anchor E055 settings.

GPU address recovery only. No runtime from this script enters the H200 model.
"""
from pathlib import Path
import ctypes as ct
import hashlib
import json
import sys

import cupy as cp
import numpy as np
from run import native, check

ROOT = Path("build/laion-ivf")
IVF55 = Path("experiments/E055_recall-h200/results/ivf-001")
LIB = ROOT / "strict256/serve.so"
INDEX = ROOT / "scale/data/30m.short.bin"
QUERY = ROOT / "graph-v1/query.npy"
HOT = 6_500_000
BASE = 7_500_000


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main(raw):
    hashes = {str(p): sha(p) for p in (
        INDEX, LIB, QUERY, Path("experiments/laion-ivf-rabitq/run.py"),
        Path("experiments/E047_h200-comparison/code/ivf_env.sh"))}
    old = json.loads((IVF55 / "run.json").read_text())
    assert old["status"] == "completed"
    q = np.load(QUERY)[:1024]
    assert q.shape == (1024, 512) and q.dtype == np.float32
    lib = native(LIB)
    handle = ct.c_void_p()
    check(lib, lib.ivf_open(bytes(INDEX), 0, ct.byref(handle)))
    gq = cp.empty((4, 512), "f4")
    ids, distances = cp.empty((4, 512), "i8"), cp.empty((4, 512), "f4")
    try:
        for p in (160, 180, 220, 275, 320, 420, 480, 600):
            arc = IVF55 / "raw" / f"ivf_p{p}.npz"
            hashes[str(arc)] = sha(arc)
            assert hashes[str(arc)] == old["raw_sha256"][str(arc)]
            with np.load(arc) as f:
                cuts, pages, final = f["cuts"], f["pages"], f["candidates"]
                assert hashlib.sha256(q.tobytes()).hexdigest() == str(f["query_sha256"])
            short = np.empty((1024, 512), "i8")
            attempts = np.zeros(256, dtype="i4")
            mismatch = []
            for k in range(256):
                sl = slice(4*k, 4*k+4)
                want = pages[cuts[2*k]:cuts[2*k+1]]
                gq.set(q[sl])
                best = None
                for attempt in range(64):
                    check(lib, lib.ivf_search(handle, p, 4, 512, gq.data.ptr,
                                              ids.data.ptr, distances.data.ptr))
                    h = ids.get()
                    assert h.min() >= 0 and h.max() < 30_000_000
                    got = np.unique(h[h >= HOT] // 8 + BASE)
                    gap = np.setxor1d(got, want, assume_unique=True).size
                    absent = [int(np.setdiff1d(a, b, assume_unique=True).size)
                              for a, b in zip(final[sl], h)]
                    key = (gap, sum(absent))
                    if best is None or key < best:
                        short[sl] = h
                        best, lacks = key, absent
                    if best == (0, 0):
                        break
                attempts[k] = attempt + 1
                if best != (0, 0):
                    mismatch.append([k, best[0], *lacks])
            print(p, "unmatched batches", mismatch, "calls", attempts.sum(), flush=True)
            # Only the closest native attempt is stored. It is never used as a
            # new set of answers or allowed to change the archived B4 union.
            with (raw / f"short_p{p}.npz").open("xb") as f:
                np.savez(f, short=short, attempts=attempts,
                         mismatch=np.asarray(mismatch, dtype="i4").reshape(-1, 6))
    finally:
        lib.ivf_close(handle)
    (raw / "inputs.json").write_text(json.dumps(dict(files=hashes, cupy=cp.__version__,
        cuda=cp.cuda.runtime.runtimeGetVersion(), numpy=np.__version__), indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))

"""Isolate native pool expansion in a fresh search handle for each large shape."""
import csv
import ctypes as ct
import json
from pathlib import Path
import sys

import cupy as cp
import numpy as np

from ivf_scan import INDEX, LIB, QUERY, native, check, sha


def main(raw):
    root = Path("experiments/E057_tuned-recall/results")
    manifest = json.loads((root/"ivf-scan-001/raw/inputs.json").read_text())["files"]
    sources = {str(p): sha(p) for p in (LIB, INDEX, QUERY)}
    assert all(manifest[k] == v for k, v in sources.items())
    (raw / "inputs.json").write_text(json.dumps(sources, indent=2) + "\n")
    q = cp.asarray(np.load(QUERY)[:1024])
    ids, score = cp.empty((128,512), "i8"), cp.empty((128,512), "f4")
    lib = native(LIB)

    def memory():
        cp.cuda.runtime.deviceSynchronize()
        free, total = cp.cuda.runtime.memGetInfo()
        return total - free

    def one(b, p):
        handle = ct.c_void_p()
        before = memory()
        check(lib, lib.ivf_open(bytes(INDEX), 0, ct.byref(handle)))
        try:
            initial = memory()
            # For p600 B120/128 use the same growth allowance that prevents
            # variable-list allocation failures. Include it in peak memory.
            prewarm = 650 if p == 600 and b >= 120 else p
            check(lib, lib.ivf_search(handle, prewarm, b, 512, q.data.ptr,
                                      ids.data.ptr, score.data.ptr))
            warm = memory()
            measurements = []
            for offset in range(0, 1025 - b, b):
                check(lib, lib.ivf_search(handle, p, b, 512, q[offset:].data.ptr,
                                          ids.data.ptr, score.data.ptr))
                measurements.append(memory())
        finally:
            lib.ivf_close(handle)
        after = memory()
        peak = max(warm, *measurements)
        return [b, p, prewarm, before, initial, warm, peak, after, peak-initial]

    # Initialize process-wide caches outside the retained samples. Never grow
    # an individual search pool by running an unrelated shape before a sample.
    print("process warmup", one(4, 350), flush=True)
    with (raw/"memory.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["B", "p", "warm_p", "base", "loaded", "warm", "peak", "released", "growth"])
        for b in (64, 96, 112, 120, 128):
            for p in (350, 420, 480, 600):
                row = one(b, p)
                writer.writerow(row)
                stream.flush()
                print(*row, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

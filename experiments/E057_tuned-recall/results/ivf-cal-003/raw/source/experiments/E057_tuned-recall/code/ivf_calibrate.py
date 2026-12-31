"""Short-scan sensitivity. Measure 81 B × nprobe shapes, then normalize at 350.

Use the original E047 device projection. Collect 12 unsampled wall windows
and 6 profiled windows per shape, one warm search per shape before each pass.
Only the native sign-code search executes. No reranking or HBF activity here.
"""
from collections import defaultdict
import ctypes as ct
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns

import numpy as np

NSYS = "build/laion-ivf/tools/nsight/opt/nvidia/nsight-systems/2026.5.2/bin/nsys"
BASE = Path("experiments/E047_h200-comparison/code")
PRIOR = Path("experiments/E057_tuned-recall/results/ivf-scan-001/raw/inputs.json")
BATCHES = (4, 8, 16, 32, 64, 96, 112, 120, 128)
PROBES = (160, 180, 220, 275, 320, 350, 420, 480, 600)


def measure(raw, mode):
    import cupy as cp
    from ivf_scan import LIB, QUERY, INDEX, native, check

    q = np.load(QUERY)[:1024]
    lib = native(LIB)
    handle = ct.c_void_p()
    check(lib, lib.ivf_open(bytes(INDEX), 0, ct.byref(handle)))
    gq = cp.empty((256, 512), "f4")
    sync = cp.cuda.runtime.deviceSynchronize
    rng = np.random.default_rng(23057)
    profiled = mode == "profile"
    repeats = 6 if profiled else 12
    rows = []

    def call(b, p, offset):
        gq[:b].set(q[offset:offset+b])
        ids = cp.empty((b, 512), "i8")
        dist = cp.empty((b, 512), "f4")
        check(lib, lib.ivf_search(handle, int(p), b, 512, gq.data.ptr,
                                  ids.data.ptr, dist.data.ptr))
        sync()
        return ids

    try:
        # Reserve a single contiguous temporary allocation before interleaving
        # shapes. The previous grow-as-needed sequence fragmented the same pool.
        # Routed list lengths vary within one setting. Use one larger warmup
        # so the allocation fits the heaviest timed input, keeping the 3600
        # MiB pool cap. This call contributes no timings or quality results.
        call(128, 650, 0)
        for b in BATCHES:
            for p in PROBES:
                ids = call(b, p, 0)
                assert int(ids.min()) >= 0 and int(ids.max()) < 30_000_000
                del ids
            sync()
            avail, total = cp.cuda.runtime.memGetInfo()
            print(mode, b, "post-warmup bytes (index and scratch only)", total-avail, flush=True)
            offsets = np.linspace(0, 1024//b - 1, min(1024//b, repeats), dtype=int) * b
            for t in range(repeats):
                start = int(offsets[t % len(offsets)])
                for p in rng.permutation(PROBES).tolist():
                    if profiled:
                        cp.cuda.nvtx.RangePush(f"ivf.{b}.p{p}.{start}")
                    tick = perf_counter_ns()
                    ids = call(b, p, start)
                    wall = (perf_counter_ns()-tick) / 1000.
                    if profiled:
                        cp.cuda.nvtx.RangePop()
                    rows.append(dict(B=b, p=p, repeat=t, start=start, wall_us=wall,
                                     post_warmup=total-avail))
                    del ids
    finally:
        lib.ivf_close(handle)
    (raw/f"{mode}.json").write_text(json.dumps(rows, indent=1)+"\n")


def calibrate(raw):
    from ivf_scan import QUERY, LIB, INDEX, sha
    sys.path.insert(0, str(BASE))
    from ivf_trace import profile, table

    prior = json.loads(PRIOR.read_text())["files"]
    checks = {str(f): sha(f) for f in [INDEX, LIB, QUERY,
              Path("experiments/laion-ivf-rabitq/run.py"), BASE/"ivf_env.sh"]}
    assert all(prior[path] == key for path, key in checks.items())
    checks[str(BASE/"ivf_trace.py")] = sha(BASE/"ivf_trace.py")
    (raw/"inputs.json").write_text(json.dumps(checks, indent=2)+"\n")
    cmd = [sys.executable, "-Bu", __file__, str(raw)]
    subprocess.run([*cmd, "plain"], check=True)
    subprocess.run([NSYS, "profile", "--sample=none", "--cpuctxsw=none", "--trace=cuda,nvtx",
                    "--cuda-graph-trace=node", "--export=sqlite", "--stats=false",
                    "-o", str(raw/"gpu"), *cmd, "profile"], check=True)
    windows = profile(raw/"gpu.sqlite")
    table(raw/"ranges.csv", windows)
    device, plain = defaultdict(list), defaultdict(list)
    for r in windows:
        device[r["b"], int(r["stage"][1:])].append([r["other_us"],r["scaled_other_us"]])
    for r in json.loads((raw/"plain.json").read_text()):
        plain[r["B"], r["p"]].append(r["wall_us"])
    output = []
    for b in BATCHES:
        batch_rows = {}
        for p in PROBES:
            v = plain[b, p]
            assert len(v) == 12 and len(device[b, p]) == 6
            wall = np.median(v)
            raw_device, projected = np.median(device[b, p], axis=0)
            assert raw_device > 0 and projected > 0
            host = max(0., wall-raw_device)
            gpu = projected*min(1., wall/raw_device)
            batch_rows[p] = dict(B=b, nprobe=p, plain_n=len(v), profile_n=len(device[b,p]),
                wall_us=wall, p25_us=np.percentile(v, 25), p75_us=np.percentile(v, 75),
                device_us=raw_device, projected_unclipped_us=projected,
                projected_gpu_us=gpu, host_us=host, projected_us=host+gpu)
        for r in batch_rows.values():
            r["ratio"] = r["projected_gpu_us"]/batch_rows[350]["projected_gpu_us"]
            r["whole_ratio"] = r["projected_us"]/batch_rows[350]["projected_us"]
            output.append(r)
    table(raw/"calibration.csv", output)
    print("PASS", len(output), "shapes", len(windows), "Nsight windows")


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    if len(sys.argv) == 2:
        calibrate(directory)
    else:
        measure(directory, sys.argv[2])

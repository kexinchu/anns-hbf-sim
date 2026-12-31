"""Collect exact B4 GPU route indices and GT membership for all screenshot RUMMY probes."""
from pathlib import Path
import sys
import json
import os
import subprocess
import numpy as np
from trace_ivf import check_truth, TIER, file_sha
sys.path.insert(0, str(TIER))
import rummy_frontier as native


def main(out):
    q, gt = check_truth()
    probes = [80, 160, 200, 260, 300, 320, 365, 480]
    sources = [TIER / name for name in ("rummy_frontier.py", "rummy_pack.py", "rummy_scan.cu")]
    (out / "inputs.json").write_text(json.dumps({
        "files": {str(x): file_sha(x) for x in sources},
        "cuda_path": os.getenv("CUDA_PATH"), "probes": probes,
        "scope": "GPU routes only. Scores and latency not measured here.",
    }, indent=2))
    bench = native.Benchmark(30, max(probes))
    assert np.array_equal(q, bench.queries) and np.array_equal(gt, bench.truth)
    cp = native.cp
    routed = {p: [] for p in probes}
    for b in range(256):
        bench.gq.set(q[4*b:4*b+4])
        dc = bench.norm[None,:] - 2*((bench.gq @ bench.rot) @ bench.cent.T)
        for p in probes:
            routed[p].append(cp.argpartition(dc, p-1, axis=1)[:, :p].get())
    truth_lists = bench.label_to_list[gt]
    peak = (cp.cuda.runtime.memGetInfo()[1] - cp.cuda.runtime.memGetInfo()[0]) / 2**30
    assert peak <= 7
    for p in probes:
        ids = np.vstack(routed[p])
        hit = (ids[:, :, None] == truth_lists[:, None, :]).any(axis=1).sum()
        assert (np.diff(np.sort(ids, axis=1), axis=1) > 0).all()
        print(p, int(hit), hit/10240, "peak", peak, flush=True)
    np.savez(out / "route.npz", lens=bench.sizes, starts=bench.starts,
             truth_lists=truth_lists, peak_gib=peak,
             **{f"p{p}": np.vstack(x) for p,x in routed.items()})
    apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                                    "--format=csv,noheader"], text=True)
    assert all(int(p) == os.getpid() for p in apps.split())


if __name__ == "__main__":
    main(Path(sys.argv[1]))

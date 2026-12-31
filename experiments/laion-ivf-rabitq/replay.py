"""Replay the real rerank candidate page IDs through EventLab and HBXim."""
import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("binary", type=Path)
    p.add_argument("candidates", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--batches", type=int, default=8)
    p.add_argument("--frames", type=int, choices=[1, 2, 4, 8], default=8)
    a = p.parse_args()
    if a.batch <= 0 or a.batches <= 0:
        p.error("batch counts must be positive")
    n_pages = 500_000
    saved = np.load(a.candidates, allow_pickle=False)
    ids = saved["candidates"][:a.batch * a.batches]
    assert len(ids) == a.batch * a.batches
    assert ((ids >= 0) & (ids < n_pages * 2)).all()
    groups = [list(dict.fromkeys((ids[i:i + a.batch] // 2).ravel().tolist()))
              for i in range(0, len(ids), a.batch)]
    pages = sorted({page for batch in groups for page in batch})
    waves = [[group[i:i + a.frames] for i in range(0, len(group), a.frames)]
             for group in groups]
    a.out.mkdir(parents=True, exist_ok=False)
    init = a.out / "initial-pages.txt"
    init.write_text("".join(f"{page}\n" for page in pages))
    raw = "".join(" ".join(map(str, wave)) + "\n" for batch in waves for wave in batch)
    raw += "QUIT\n"
    (a.out / "requests.txt").write_text(raw)
    t0 = perf_counter()
    run = subprocess.run([str(a.binary.resolve()), str(n_pages), str(a.frames),
                          "--init-pages", str(init.resolve())],
                         input=raw, text=True, capture_output=True, timeout=900)
    wall = perf_counter() - t0
    (a.out / "receipts.txt").write_text(run.stdout)
    (a.out / "stderr.txt").write_text(run.stderr)
    run.check_returncode()
    lines = iter(run.stdout.splitlines())
    assert next(lines) == f"READY {n_pages} {a.frames}"
    before = 0
    result = []
    for i, batch in enumerate(waves):
        start = before
        for wave in batch:
            state, timestamp, completed = next(lines).split()
            assert state == "DONE" and int(completed) == len(wave) and int(timestamp) > before
            before = int(timestamp)
        result.append(dict(batch=i, queries=a.batch, unique_pages=len(groups[i]),
                           logical_read_bytes=len(groups[i]) * 4096, waves=len(batch),
                           modeled_read_and_hbm_us=(before - start) / 1e6,
                           measured_gpu_rerank_us=float(saved["rerank_us"][i])))
    assert next(lines, None) is None
    report = dict(layout="original row order, two FP32 D512 vectors per 4 KiB page",
                  request_policy="first-touch dedup within batch, serial waves",
                  frames=a.frames, initialization_pages=len(pages),
                  initialization_excluded=True, hardware_calibrated=False,
                  simulator_wall_s=wall, batches=result)
    (a.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()

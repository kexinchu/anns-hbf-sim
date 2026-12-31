"""Record a fresh CLI-created E004 run without touching previous evidence."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys

import numpy as np

exp = Path("experiments/E004_single-copy-layout")
run = exp / "results" / sys.argv[1]
metadata = run / "run.json"
raw = run / "raw"
info = json.loads(metadata.read_text())
if info["status"] != "pending" or any(raw.iterdir()):
    raise SystemExit("Create a new run ID with the research CLI")
cfg = exp / "configs/layout.json"
inputs = [cfg, Path("experiments/E001_media-crossover/code/replay.py"), Path("experiments/E001_media-crossover/configs/grid.json"), exp / "code/execute.py", exp / "code/layout.py",
          Path("experiments/laion-ivf-rabitq/tier-frontier/spann30_media.cpp"),
          Path("experiments/laion-ivf-rabitq/scale256/stream30/media.cpp"),
          Path("experiments/laion-ivf-rabitq/scale256/stream30/media.py")]
versions = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
versions["git_head"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
cpu = next(x.split(":", 1)[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines()
           if x.startswith("model name"))
cmd = ["env", "OPENBLAS_NUM_THREADS=1", "OMP_NUM_THREADS=1", "nice", "-n", "12",
       ".venv/bin/python", "-B", str(exp / "code/layout.py"), str(raw)]
env = dict(python=sys.version, numpy=np.__version__, cpu=cpu, platform=platform.platform(),
           compiler=subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
           gpu="CPU only, imported RTX 4060 Laptop GPU and control times", threads=1,
           tmpdir=str(raw), affinity=sorted(os.sched_getaffinity(0)))
notes = "Layout projection only, no new GPU measurement. Repeated queries are dependent. No host runtime used as media timing."
info.update(started_at=datetime.datetime.now(datetime.timezone.utc).isoformat(), status="running",
            command=shlex.join(cmd), working_directory=str(Path.cwd()), source_versions=versions,
            dataset={"name":"LAION 30M GPU answer traces","queries":1024,"truth":"30m.gt.npy[256:1280]",
                     "version":"See raw/input-sha256.json for per-input SHA-256, exact slices and shared code."},
            environment=env, config_paths=[str(cfg)], notes=notes)
metadata.write_text(json.dumps(info, indent=2) + "\n")
with (raw / "stdout.log").open("x") as log:
    proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
info.update(finished_at=datetime.datetime.now(datetime.timezone.utc).isoformat(), exit_code=proc.returncode,
            status="completed" if proc.returncode == 0 else "failed",
            raw_paths=[str(p) for p in sorted(raw.iterdir()) if p.is_file()])
if proc.returncode:
    info["notes"] += " Replay failed, see stdout.log."
metadata.write_text(json.dumps(info, indent=2) + "\n")
print((raw / "stdout.log").read_text())
raise SystemExit(proc.returncode)

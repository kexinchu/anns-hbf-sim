"""Execute one reserved T030 run, preserving both success and failure metadata."""
from datetime import datetime, timezone
from pathlib import Path
from hashlib import sha256
import json
import os
import platform
import shlex
import subprocess
import sys
import numpy as np

def now():
    return datetime.now(timezone.utc).isoformat()

def digest(f):
    import hashlib
    with Path(f).open("rb") as src:
        return hashlib.file_digest(src,"sha256").hexdigest()

exp=Path("experiments/E014_delivery-prefetch")
cfg=exp/"configs/pipeline.json"
folder=exp/"results"/sys.argv[1]
raw=folder/"raw"
meta=folder/"run.json"
info=json.loads(meta.read_text())
if info["status"]!="pending" or any(raw.iterdir()):
    raise SystemExit("Create a fresh E014 run with research.py")
cmd=["env","OPENBLAS_NUM_THREADS=1","OMP_NUM_THREADS=1","nice","-n","12",
     ".venv/bin/python","-B",str(exp/"code/model.py"),str(raw)]
src = [cfg,*sorted((exp/"code").glob("*.py")),Path("experiments/E012_bandwidth-prefetch/code/pipeline.py")]
source=dict(git=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
            sha256={str(f):digest(f) for f in src})
cpu=next(v for v in Path("/proc/cpuinfo").read_text().splitlines() if v.startswith("model name"))
env=dict(cpu=cpu.split(":",1)[1].strip(),python=sys.version,numpy=np.__version__,platform=platform.platform(),
         compiler=subprocess.check_output(["g++","--version"],text=True).splitlines()[0],
         max_threads=1,gpu="CPU-only replay. Existing E011 & E013 RTX 4060 Laptop stage times.")
info.update(status="running",started_at=now(),working_directory=str(Path.cwd()),command=shlex.join(cmd),
            source_versions=source,config_paths=[str(cfg)],environment=env,
            dataset=dict(name="LAION 30M SPANN p35 B4 E011 & E013 paired-001",queries=1024,passes=2,
                         truth="30m.gt.npy[256:1280]",sha256_manifest=str(raw/"inputs.json")),
            notes="No GPU used. Serialized host+GPU stages, simulated HBF, charged hypothetical extra costs. No real DMA.")
inputs=[Path(f"experiments/{d}/analysis/stages.npz") for d in ("E011_gpu-delivery","E013_selective-return")]
inputs.append(Path("build/tier30/spann/staged/p35.npz"))
(raw/"inputs.json").write_text(json.dumps({str(p):digest(p) for p in inputs},indent=2)+"\n")
meta.write_text(json.dumps(info,indent=2)+"\n")
with (raw/"stdout.log").open("x") as log:
    proc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
files=sorted(f for f in raw.iterdir() if f.is_file())
info.update(status="completed" if proc.returncode==0 else "failed",exit_code=proc.returncode,
            raw_paths=[str(f) for f in files],raw_sha256={str(f):digest(f) for f in files},finished_at=now())
if proc.returncode:
    info["notes"]+=" See preserved log for error. Use a fresh run after correction."
meta.write_text(json.dumps(info,indent=2)+"\n")
print((raw/"stdout.log").read_text())
sys.exit(proc.returncode)

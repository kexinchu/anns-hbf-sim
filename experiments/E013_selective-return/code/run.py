"""Launch one fresh, reserved experiment and persist provenance even on error."""
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import os
import platform
import subprocess
import shlex
import sys

def utc():
    return datetime.now(timezone.utc).isoformat()

def sha(path):
    with Path(path).open("rb") as f:
        import hashlib
        return hashlib.file_digest(f, "sha256").hexdigest()

def device():
    return subprocess.check_output(["nvidia-smi",
        "--query-gpu=timestamp,name,driver_version,memory.used,utilization.gpu,clocks.sm,temperature.gpu",
        "--format=csv"], text=True).strip()

exp = Path("experiments/E013_selective-return")
bench = Path("experiments/laion-ivf-rabitq/tier-frontier")
cfg = exp/"configs/paired.json"
run = exp/"results"/sys.argv[1]
raw = run/"raw"
record = run/"run.json"
meta = json.loads(record.read_text())
if meta["status"] != "pending" or list(raw.iterdir()):
    raise RuntimeError("Use research.py run to allocate a fresh run")
files = [bench/p for p in ("spann30_query.py","spann30_query.cu","spann30_staged.py",
         "spann30_media.cpp","spann30_media.py","graph30/env.sh","../scale256/strongdram/env.sh")]
files += list((exp/"code").glob("*.py")) + [Path("experiments/E009_aligned-replica/code/align.cu"),exp/"code/select.cu",Path("experiments/E011_gpu-delivery/code/transport.cu"),exp/"code/sink.cpp",Path("experiments/E010_partial-layout/code/partial.py"), Path("experiments/E008_gpu-single-copy/code/layout.cu"), Path("experiments/E001_media-crossover/code/replay.py"), Path("experiments/E001_media-crossover/configs/grid.json"), exp/"code/reserve.sh", cfg]
payload = Path("build/tier30/spann")
dataset = [payload/x for x in ("directory.npz","index.json","index/HeadIndex/graph.bin",
           "index/HeadIndex/tree.bin","index/SPTAGHeadVectors.bin","staged/p35.npz","posting_ids.i32")]
dataset += [Path("build/laion-ivf/graph-v1/query.npy"),Path("build/laion-ivf/scale/data/30m.gt.npy")]
dataset += [Path("experiments/E004_single-copy-layout/results/layout-001/raw")/n for n in ("layout.npz","input-sha256.json")]
dataset.append(Path("experiments/E009_aligned-replica/results/paired-001/raw/aligned.npz"))
image=payload/"posting.f16.img"
stat=image.stat()
run_args=[sys.executable,str(exp/"code/bench.py"),str(raw),*sys.argv[2:]]
command="bash experiments/E013_selective-return/code/reserve.sh " + shlex.join(sys.argv[1:])
gpu=device()
meta.update(status="running",started_at=utc(),working_directory=str(Path.cwd()),command=command,
    source_versions=dict(git=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                         sha256={str(p):sha(p) for p in files}),
    dataset=dict(name="LAION 30M FP16 512-d SPANN, test q[:1024] gt[256:1280]",
                 source="local 30M fixed-tier benchmark",sha256={str(p):sha(p) for p in dataset},
                 page_image=dict(path=str(image),bytes=stat.st_size,mtime_ns=stat.st_mtime_ns)),
    environment=dict(kernel=platform.platform(),cpu="i7-12650H",python=sys.version,
                     gpu_start=gpu,dependencies="versions captured in stdout, existing project .venv",
                     lock="build/laion-ivf/scale/data/30m.gpu.lock"),
    config_paths=[str(cfg)])
record.write_text(json.dumps(meta,indent=2)+"\n")
with (raw/"stdout.log").open("x") as log:
    ret = subprocess.run(run_args,stdout=log,stderr=subprocess.STDOUT)
meta.update(status="completed" if ret.returncode==0 else "failed",exit_code=ret.returncode,
            finished_at=utc(),raw_paths=[str(p) for p in sorted(raw.iterdir())],
            notes="Logged batch-stage replay; warmups excluded." if ret.returncode==0 else
                  "Failure preserved in raw/stdout.log. No performance conclusion.")
meta["environment"]["gpu_end"]=device()
meta["raw_sha256"]={p:sha(p) for p in meta["raw_paths"]}
record.write_text(json.dumps(meta,indent=2)+"\n")
sys.exit(ret.returncode)

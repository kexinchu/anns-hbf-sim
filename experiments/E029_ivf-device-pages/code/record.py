"""Reserve the local experiment device and record a new immutable process execution."""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import tarfile
import time


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_id")
    p.add_argument("resource",choices=("gpu","cpu"))
    p.add_argument("command",nargs=argparse.REMAINDER)
    a=p.parse_args()
    exp=Path(__file__).resolve().parents[1]
    root=exp.parents[1]
    cmd=Path("/home/kexin/DAC-2027/System/shared/research-project-manager/scripts/research.py")
    subprocess.run(["python3",cmd,"run",root,"E029",a.run_id],check=True)
    run=exp/"results"/a.run_id
    raw=run/"raw"
    manifest=run/"run.json"
    m=json.loads(manifest.read_text())
    args=[v.replace("{raw}",str(raw)) for v in a.command]
    lockpath=(root/"build/laion-ivf/scale/data/30m.gpu.lock" if a.resource=="gpu"
              else Path("/tmp/anns-hbf-e029-cpu.lock"))
    with lockpath.open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        files=sorted(exp.glob("code/*.*"))
        files.extend([exp/"configs/paired.json",exp/"configs/inputs.json",
                      root/"experiments/laion-ivf-rabitq/scale256/refine.cu",
                      root/"experiments/laion-ivf-rabitq/scale256/spill.py",
                      root/"experiments/laion-ivf-rabitq/scale/bench.py",
                      root/"experiments/laion-ivf-rabitq/scale256/stream30/media.cpp"])
        source={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
        with tarfile.open(raw/"sources.tar.gz","x:gz") as archive:
            for f in files:
                archive.add(f,arcname=str(f.relative_to(root)),recursive=False)
        m.update(started_at=utc(),status="running",command=shlex.join(args),working_directory=str(root),
                 source_versions=dict(source,git=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()),
                 environment=dict(platform=platform.platform(),lock=str(lockpath),python=platform.python_version(),
                                  OMP_NUM_THREADS=os.getenv("OMP_NUM_THREADS"),OPENBLAS_NUM_THREADS=os.getenv("OPENBLAS_NUM_THREADS")),
                 dataset=dict(name="LAION 30M IVF-RaBitQ, nprobe=350",config="configs/paired.json",
                              archive="build/tier-frontier/ivf/warm30m/30m.p350.w256.n1024.npz"),
                 config_paths=[str((exp/"configs/paired.json").relative_to(root))])
        manifest.write_text(json.dumps(m,indent=2)+"\n")
        rc=1
        with (raw/"run.log").open("x") as log:
            try:
                if a.resource=="gpu":
                    gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,uuid,driver_version,memory.used,memory.total",
                                                 "--format=csv,noheader"],text=True).strip()
                    apps=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,used_memory",
                                                  "--format=csv,noheader"],text=True).strip()
                    m["environment"].update(gpu=gpu,other_gpu_apps=apps)
                    if apps: raise RuntimeError(f"GPU has external compute processes: {apps}")
                start=time.monotonic()
                rc=subprocess.run(args,cwd=root,stdout=log,stderr=subprocess.STDOUT,timeout=900).returncode
                m["elapsed_s"]=time.monotonic()-start
            except Exception as e:
                print(repr(e),file=log)
            finally:
                m.update(status="completed" if rc==0 else "failed",exit_code=rc,finished_at=utc(),
                         raw_paths=[str(p.relative_to(root)) for p in sorted(raw.glob("*")) if p.is_file() and p.stat().st_size],
                         notes="See captured command and log. GPU calls run under the project device lock." if a.resource=="gpu"
                               else "CPU-only run using the experiment lock.")
                manifest.write_text(json.dumps(m,indent=2)+"\n")
    print(a.run_id,m["status"],rc,flush=True)
    raise SystemExit(rc)


if __name__=="__main__":
    main()

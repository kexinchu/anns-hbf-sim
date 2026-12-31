"""Run E010 once, record source versions, environment, logs and file checksums."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import numpy as np

EXP=Path("experiments/E010_partial-layout")
E1=Path("experiments/E001_media-crossover")


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(1<<22),b""):
            h.update(block)
    return h.hexdigest()


def main(run_id):
    run=EXP/"results"/run_id
    raw=run/"raw"
    path=run/"run.json"
    meta=json.loads(path.read_text())
    assert meta["status"]=="pending" and not list(raw.iterdir())
    cfg=EXP/"configs/partial.json"
    files=[cfg,EXP/"code/partial.py",EXP/"code/run.py",EXP/"code/measure.py",EXP/"code/pages.py",
           E1/"code/replay.py", E1/"configs/grid.json",
           Path("experiments/laion-ivf-rabitq/tier-frontier/spann30_media.cpp")]
    versions={str(p):sha(p) for p in files}
    versions["repository"]=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    cmd=["env","OPENBLAS_NUM_THREADS=1","OMP_NUM_THREADS=1","MKL_NUM_THREADS=1",
         "nice","-n","15",".venv/bin/python","-B",str(EXP/"code/measure.py"),str(raw)]
    cpu=next(s.split(":",1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
             if s.startswith("model name"))
    meta.update(status="running",started_at=now(),working_directory=str(Path.cwd()),command=" ".join(cmd),
                source_versions=versions,config_paths=[str(cfg)],
                environment={"python":sys.version,"numpy":np.__version__,"cpu":cpu,"os":platform.platform(),
                "g++":subprocess.check_output(["g++","--version"],text=True).splitlines()[0],
                "threads":1,"gpu":"CPU-only structure and HBF replay","nice":15},
                dataset={"name":"LAION 30M SPANN p35 from E009", "version":"E004 layout-001 + E009 paired-001",
                         "manifest":str(raw/"manifest.json")})
    path.write_text(json.dumps(meta,indent=2)+"\n")
    # Parent already runs at nice 15. Do not add a second +15.
    with (raw/"log.txt").open("x") as log:
        p=subprocess.run(cmd[:4]+cmd[7:],stdout=log,stderr=subprocess.STDOUT)
    meta.update(status="failed" if p.returncode else "completed",finished_at=now(),exit_code=p.returncode,
                raw_paths=sorted(str(f) for f in raw.iterdir()),
                notes="Failure retained in log.txt" if p.returncode else
                "Real routed addresses, simulated waits. No new GPU performance result.")
    if not p.returncode:
        meta["raw_sha256"]={str(f):sha(f) for f in sorted(raw.iterdir())}
    path.write_text(json.dumps(meta,indent=2)+"\n")
    print((raw/"log.txt").read_text())
    raise SystemExit(p.returncode)


if __name__=="__main__":
    main(sys.argv[1])

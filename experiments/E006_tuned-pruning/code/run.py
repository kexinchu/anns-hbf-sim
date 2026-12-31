"""Record each E006 sweep in a distinct research-project-manager run directory."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np

HERE=Path("experiments/E006_tuned-pruning")
E2=Path("experiments/E002_adaptive-postings")
SPTAG=Path("build/tier-frontier/upstream/SPANN-2022")


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def execute(run_id):
    run=HERE / "results" / run_id
    raw=run / "raw"
    path=run / "run.json"
    meta=json.loads(path.read_text())
    assert meta["status"]=="pending" and not list(raw.iterdir())
    cfg=HERE/"configs/grid.json"
    sources=[cfg,HERE/"code/tune.py",HERE/"code/run.py", E2/"code/online.py", E2/"code/prefix.py",
             E2/"configs/preregistered.json", SPTAG/"AnnService/src/Core/SPANN/SPANNIndex.cpp",
             SPTAG/"AnnService/inc/Core/SPANN/ParameterDefinitionList.h"]
    versions={str(p):sha(p) for p in sources}
    versions["repository"]=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    versions["SPTAG"]=subprocess.check_output(["git","-C",str(SPTAG),"rev-parse","HEAD"],text=True).strip()
    inputs=json.loads((E2/"results/prefix-001/raw/manifest.json").read_text())
    for p,record in inputs.items():
        assert sha(Path(p))==record["sha256"]
    for f in ["p64.npz","frozen.json"]:
        p=E2/"results/prefix-001/raw"/f
        inputs[str(p)]={"bytes":p.stat().st_size,"sha256":sha(p)}
    (raw/"manifest.json").write_text(json.dumps(inputs,indent=2)+"\n")
    cmd=["env","OPENBLAS_NUM_THREADS=1","OMP_NUM_THREADS=1","MKL_NUM_THREADS=1",
         "nice","-n","15",".venv/bin/python","-B",str(HERE/"code/tune.py"),str(raw)]
    cpu=next(s.split(":",1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
             if s.startswith("model name"))
    meta.update(status="running",started_at=now(),working_directory=str(Path.cwd()),command=" ".join(cmd),
                source_versions=versions,config_paths=[str(cfg)],
                environment={"python":sys.version,"numpy":np.__version__,"cpu":cpu,"os":platform.platform(),
                             "threads":1,"gpu":"CPU-only saved routes","nice":15},
                dataset={"name":"LAION 30M held-out p64 routes","version":"E002 prefix-001 fingerprinted inputs",
                         "manifest":str(raw/"manifest.json")})
    path.write_text(json.dumps(meta,indent=2)+"\n")
    with (raw/"log.txt").open("x") as log:
        p=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
    meta.update(status="failed" if p.returncode else "completed",finished_at=now(),exit_code=p.returncode,
                raw_paths=sorted(str(f) for f in raw.iterdir()),notes="Failure retained in log.txt" if p.returncode
                else "Offline native rule comparison only. No reranking run or hardware speed claim.")
    path.write_text(json.dumps(meta,indent=2)+"\n")
    print((raw/"log.txt").read_text())
    raise SystemExit(p.returncode)


if __name__=="__main__":
    execute(sys.argv[1])

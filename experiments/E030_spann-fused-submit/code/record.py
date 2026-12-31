"""Reserve the experiment resource and preserve a fresh run and its source snapshot."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shlex
import subprocess
import tarfile
import time

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("resource", choices=["cpu", "gpu"])
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}",args.run_id) or not args.command:
        parser.error("specify a fresh run ID and an executable")
    cfg_path = EXP / "configs/paired.json"
    cfg = json.loads(cfg_path.read_text())
    run = EXP / "results" / args.run_id
    run.mkdir()
    raw = run / "raw"
    raw.mkdir()
    receipt = run / "run.json"
    cmd = [x.replace("{raw}", str(raw)) for x in args.command]
    lockpath = ROOT / cfg[args.resource+"_lock"]
    files = sorted(p for d in ("code","configs","analysis","verification")
                   for p in (EXP/d).glob("*") if p.suffix in (".cu",".py",".json",".cpp"))
    dependencies = json.loads((EXP/"configs/inputs.json").read_text())
    files.extend(ROOT/p for p in dependencies["source_files"])
    meta = dict(run_id=args.run_id,experiment_id="E030",status="pending",created_at=now(),
                command=shlex.join(cmd),working_directory=str(ROOT),
                source_versions={"git":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()},
                environment=dict(platform=platform.platform(),lock=str(lockpath),
                                 python=platform.python_version(),omp=os.environ.get("OMP_NUM_THREADS")),
                dataset={"name":"LAION 30M SPANN p35","manifest":str((EXP/"configs/inputs.json").relative_to(ROOT))},
                config_paths=[str(p.relative_to(ROOT)) for p in (cfg_path,EXP/"configs/inputs.json")])
    def save():
        receipt.write_text(json.dumps(meta,indent=2,ensure_ascii=False)+"\n")
    save()
    with lockpath.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        start=time.monotonic()
        meta.update(status="running",started_at=now())
        save()
        result=1
        with (raw/"run.log").open("x") as log:
            try:
                if args.resource=="gpu":
                    meta["environment"]["gpu"]=subprocess.check_output(["nvidia-smi","--query-gpu=name,uuid,driver_version,memory.used,memory.total,utilization.gpu","--format=csv,noheader"],text=True).strip()
                    other=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,used_memory","--format=csv,noheader"],text=True).strip()
                    if other:
                        raise RuntimeError("GPU already has compute processes: "+other)
                with tarfile.open(raw/"source.tar.gz","x:gz") as archive:
                    for path in files:
                        name=str(path.relative_to(ROOT))
                        meta["source_versions"][name]=hashlib.sha256(path.read_bytes()).hexdigest()
                        archive.add(path,arcname=name,recursive=False)
                result=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=900).returncode
            except Exception as err:
                print(repr(err),file=log)
        digests = {}
        for p in sorted(raw.rglob("*")):
            if p.is_file() and p.stat().st_size:
                with p.open("rb") as f:
                    digests[str(p.relative_to(ROOT))] = hashlib.file_digest(f,"sha256").hexdigest()
        meta.update(status="completed" if result==0 else "failed",finished_at=now(),exit_code=result,
                    elapsed_s=time.monotonic()-start,raw_paths=list(digests),raw_sha256=digests,
                    notes="CUDA execution is local. H200 scaling and HBF service are conditional model results.")
        save()
    print(args.run_id,meta["status"],round(meta["elapsed_s"],2),"s",flush=True)
    raise SystemExit(result)


if __name__=="__main__":
    main()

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


def now():
    return datetime.now(timezone.utc).isoformat()


def main(experiment=EXP, shared_checks=None, *, archive_empty=False):
    shared_checks = shared_checks or {}
    root = experiment.parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("resource", choices=["cpu", "gpu"] + list(shared_checks))
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}",args.run_id) or not args.command:
        parser.error("specify a fresh run ID and an executable")
    cfg_path = experiment / "configs/paired.json"
    cfg = json.loads(cfg_path.read_text())
    shared = args.resource in shared_checks
    if shared and not shared_checks[args.resource](args.command):
        parser.error("command does not match the requested shared reservation")
    run = experiment / "results" / args.run_id
    run.mkdir()
    raw = run / "raw"
    raw.mkdir()
    receipt = run / "run.json"
    cmd = [x.replace("{raw}", str(raw)) for x in args.command]
    lockpath = root / cfg[("gpu" if shared else args.resource)+"_lock"]
    files = sorted(p for d in ("code","configs","analysis","verification")
                   for p in (experiment/d).glob("*") if p.suffix in (".cu",".py",".json",".cpp",".hpp",".cuh"))
    dependencies = json.loads((experiment/"configs/inputs.json").read_text())
    files.extend(root/p for p in dependencies["source_files"])
    meta = dict(run_id=args.run_id,experiment_id=experiment.name.split("_", 1)[0],status="pending",created_at=now(),raw_paths=[],
                command=shlex.join(cmd),working_directory=str(root),
                source_versions={"git":subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip()},
                environment=dict(platform=platform.platform(),lock=str(lockpath),
                                 python=platform.python_version(),omp=os.environ.get("OMP_NUM_THREADS")),
                dataset={"name":"LAION 30M SPANN p35","manifest":str((experiment/"configs/inputs.json").relative_to(root))},
                config_paths=[str(p.relative_to(root)) for p in (cfg_path,experiment/"configs/inputs.json")])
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
                if args.resource=="gpu" or shared:
                    meta["environment"]["gpu"]=subprocess.check_output(["nvidia-smi","--query-gpu=name,uuid,driver_version,memory.used,memory.total,utilization.gpu","--format=csv,noheader"],text=True).strip()
                    other=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,used_memory","--format=csv,noheader"],text=True).strip()
                    meta["environment"]["co_resident_compute_processes"] = other
                    meta["environment"]["reservation_mode"] = args.resource
                    if shared:
                        memory = subprocess.check_output(["nvidia-smi","--query-gpu=memory.free,memory.used",
                                                          "--format=csv,noheader,nounits"], text=True).strip()
                        available, used = map(int, memory.split(","))
                        if min(available, 7168 - used) < 1280:
                            raise RuntimeError("less than 1280 MiB available inside the 7 GiB device budget")
                    elif other:
                        raise RuntimeError("GPU already has compute processes: "+other)
                with tarfile.open(raw/"source.tar.gz","x:gz") as archive:
                    for path in files:
                        name=str(path.relative_to(root))
                        meta["source_versions"][name]=hashlib.sha256(path.read_bytes()).hexdigest()
                        archive.add(path,arcname=name,recursive=False)
                if args.resource == "gpu-shared-timing":
                    with (raw/"gpu-process-samples.txt").open("x") as samples:
                        observe = subprocess.Popen(["nvidia-smi","pmon","-s","um","-d","1","-o","DT"],
                                                   stdout=samples,stderr=subprocess.STDOUT)
                        try:
                            result=subprocess.run(cmd,cwd=root,stdout=log,stderr=subprocess.STDOUT,timeout=cfg.get("timeout_s", 900)).returncode
                        finally:
                            observe.terminate()
                            observe.wait()
                else:
                    result=subprocess.run(cmd,cwd=root,stdout=log,stderr=subprocess.STDOUT,timeout=cfg.get("timeout_s", 900)).returncode
            except Exception as err:
                print(repr(err),file=log)
        digests = {}
        raw_paths = []
        for p in sorted(raw.rglob("*")):
            if p.is_file() and (archive_empty or p.stat().st_size):
                key = str(p.relative_to(root))
                with p.open("rb") as f:
                    digests[key] = hashlib.file_digest(f,"sha256").hexdigest()
                # A zero-row binary stream is hashable input for the next run.
                # The project evidence index separately requires nonempty files.
                if p.stat().st_size:
                    raw_paths.append(key)
        meta.update(status="completed" if result==0 else "failed",finished_at=now(),exit_code=result,
                    elapsed_s=time.monotonic()-start,raw_paths=raw_paths,raw_sha256=digests,
                    notes="CUDA execution is local. H200 scaling and HBF service are conditional model results.")
        save()
    print(args.run_id,meta["status"],round(meta["elapsed_s"],2),"s",flush=True)
    raise SystemExit(result)


if __name__=="__main__":
    main()

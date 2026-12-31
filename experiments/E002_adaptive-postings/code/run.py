"""Record a new research-project-manager run, including failures and input hashes."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import os
import subprocess
import sys
import numpy as np

HERE = Path("experiments/E002_adaptive-postings")
SPANN = Path("build/tier30/spann")
BENCH = Path("experiments/laion-ivf-rabitq/tier-frontier")


def stamp():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def main(run_id):
    run = HERE / "results" / run_id
    info = run / "run.json"
    raw = run / "raw"
    meta = json.loads(info.read_text())
    assert meta["status"] == "pending" and not list(raw.iterdir())
    script = HERE / "code/prefix.py"
    config = HERE / "configs/preregistered.json"
    inputs = [SPANN / p for p in (
        "directory.npz", "validation/gt_final.npz", "validation/calibration_head_routes.npz",
        "index/SPTAGHeadVectors.bin", "staged/p64.npz", "staged/p96.npz", "index.json")]
    inputs += [Path("build/laion-ivf") / p for p in (
        "graph-v1/query.npy", "data/query.npy", "scale/data/30m.gt.npy")]
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    cmd = [".venv/bin/python", str(script), str(raw)]
    cpu = next(s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
               if s.startswith("model name"))
    versions = {
        "base":subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(),
        "SPTAG":subprocess.check_output(
            ["git","-C","build/tier-frontier/upstream/SPANN-2022","rev-parse","HEAD"],
            text=True).strip(),
    }
    for src in [script, HERE / "code/run.py", config, BENCH / "spann30_query.py",
                BENCH / "spann30_calibrate.py", BENCH / "spann30_materialize.py",
                BENCH / "spann30_staged.py"]:
        versions[str(src)] = sha(src)
    meta.update(status="running", started_at=stamp(), working_directory=str(Path.cwd()),
                command="env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 " + " ".join(cmd),
                source_versions=versions,
                environment={"python":sys.version,"numpy":np.__version__,"os":platform.platform(),
                             "cpu":cpu,"cpu_threads":1,"gpu":"offline saved routes only"},
                dataset={"name":"LAION 30M","split":"256 calibration, 1024 evaluation",
                         "version":"manifest contains input SHA-256", "manifest":str(raw/"manifest.json")},
                config_paths=[str(config)])
    info.write_text(json.dumps(meta, indent=2)+"\n")
    manifest = {str(p):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in inputs}
    (raw / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    with (raw / "log.txt").open("x") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    meta.update(finished_at=stamp(),exit_code=proc.returncode,
                status="completed" if proc.returncode == 0 else "failed",
                raw_paths=sorted(str(p) for p in raw.iterdir()),
                notes="Offline analysis, no GPU work. Full archived route coverage audited per query."
                      if proc.returncode == 0 else "Check log.txt for exception; preserve this run and use a new ID.")
    info.write_text(json.dumps(meta, indent=2)+"\n")
    print((raw / "log.txt").read_text())
    sys.exit(proc.returncode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    main(parser.parse_args().run_id)

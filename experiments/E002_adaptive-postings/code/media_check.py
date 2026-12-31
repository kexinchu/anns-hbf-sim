"""Post-hoc online-equivalence and HBF service check of the frozen p64 policy."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import traceback

import numpy as np
from online import Policy
from prefix import squared_distances
from run import HERE, SPANN, BENCH, sha

sys.path.insert(0, str(BENCH))
import spann30_media as media

SOURCE = HERE / "results/prefix-001/raw"
CONFIG = HERE / "configs/media.json"


def evaluate(raw):
    settings = json.loads(CONFIG.read_text())
    trace = np.load(SOURCE / "p64.npz")
    queries = np.load("build/laion-ivf/graph-v1/query.npy")[:1024]
    archive = np.load(SPANN / "staged/p64.npz")
    directory = np.load(SPANN / "directory.npz")
    offsets = directory["offsets"]
    rank = archive["selected_heads"]
    vectors = np.memmap(SPANN / "index/SPTAGHeadVectors.bin", "<f4", "r", offset=8,
                        shape=(len(directory["heads"]),512))
    d = squared_distances(np.tile(queries, [2,1]), rank, vectors)
    online = Policy(directory["counts"], offsets)
    log = dict()
    series = []
    masks = {}
    for name in settings["policies"]:
        depth = trace[f"{name}_depth"].reshape(-1)
        mask = archive["active"] & (np.arange(64) < depth[:, None])
        masks[name] = mask
        if name == "price_0.953":
            for dtype in ("f4", "f8"):
                decisions = online(rank, d.astype(dtype))
                log[f"{dtype}_mask_mismatches"] = int(np.count_nonzero(decisions != mask))
                np.testing.assert_array_equal(decisions, mask)
        pages = trace[f"{name}_pages"].reshape(-1)
        for i in range(512):
            rows = slice(i*4,i*4+4)
            heads = np.unique(rank[rows][mask[rows]])
            first, end = offsets[heads], offsets[heads+1]
            assert (end - first).sum() == pages[i]
            wait = media.demand_ms(first, end) * 1e3
            series.append(dict(policy=name, repeat=i//256, batch=i%256,
                               pages=int(pages[i]), wait_us=wait))
    with (raw / "batches.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f,fieldnames=series[0])
        writer.writeheader()
        writer.writerows(series)
    times = {p:np.array([r["wait_us"] for r in series if r["policy"]==p])
             for p in settings["policies"]}
    np.testing.assert_allclose(times["fixed_64"], archive["data"][:, 5]*1e3, rtol=0, atol=1e-9)
    log["full_wait_max_abs_error_us"] = float(np.max(np.abs(times["fixed_64"] - archive["data"][:,5]*1e3)))
    log["online_mask_bits"] = masks["price_0.953"].size
    log["wait_us"] = {p:dict(mean=v.mean(), p95=np.percentile(v,95), p99=np.percentile(v,99))
                      for p,v in times.items()}
    extra = (times["price_0.953"] - times["fixed_34"]).reshape(2,256).mean(0)
    log["average_saving_us"] = -extra.mean()
    log["slower_batches_pooled_repeats"] = int(np.sum(extra > 0))
    log["largest_increase_us"] = float(extra.max())
    (raw / "checks.json").write_text(json.dumps(log, indent=2)+"\n")
    print(json.dumps(log, indent=2))


def main(run_id):
    run = HERE / "results" / run_id
    metadata = run / "run.json"
    meta = json.loads(metadata.read_text())
    assert meta["status"]=="pending"
    raw = run / "raw"
    upstream = json.loads((SOURCE.parent / "run.json").read_text())
    versions = {str(p):sha(p) for p in (HERE / "code/media_check.py", HERE / "code/online.py",
                HERE / "code/prefix.py", HERE / "code/run.py", BENCH / "spann30_media.cpp",
                BENCH / "spann30_media.py", CONFIG)}
    versions["base"] = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    metadata_time = lambda: datetime.now(timezone.utc).isoformat()
    meta.update(status="running", started_at=metadata_time(), working_directory=str(Path.cwd()),
                command=f"env PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python {HERE}/code/media_check.py {run_id}",
                source_versions=versions,environment={**upstream["environment"],"python":sys.version,
                "numpy":np.__version__, "os":platform.platform(), "compiler":subprocess.check_output(
                    ["c++","--version"],text=True).splitlines()[0]},
                config_paths=[str(CONFIG)],dataset={"source":"prefix-001", "manifest":str(raw/"inputs.json")})
    metadata.write_text(json.dumps(meta,indent=2)+"\n")
    try:
        inventory = json.loads((SOURCE / "manifest.json").read_text())
        for path,entry in inventory.items():
            assert sha(Path(path)) == entry["sha256"]
        for path in (SOURCE / "frozen.json", SOURCE / "p64.npz"):
            inventory[str(path)] = dict(sha256=sha(path),bytes=path.stat().st_size)
        (raw / "inputs.json").write_text(json.dumps(inventory,indent=2)+"\n")
        with tempfile.TemporaryDirectory(dir=run) as tmp:
            media.BUILD = Path(tmp).resolve()
            evaluate(raw)
        meta.update(status="completed",exit_code=0,notes="Post-hoc replay only. No GPU work or latency extrapolation.")
    except Exception:
        (raw / "failure.txt").write_text(traceback.format_exc())
        meta.update(status="failed",exit_code=1,notes="See failure.txt for exact error")
        raise
    finally:
        meta.update(finished_at=metadata_time(),raw_paths=sorted(str(p) for p in raw.iterdir()))
        metadata.write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    main(sys.argv[1])

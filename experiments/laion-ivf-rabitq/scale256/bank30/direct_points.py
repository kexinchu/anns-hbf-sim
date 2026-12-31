"""Consolidate measured per-arrival trials separately from time-dilated SLA estimates."""
import json
from pathlib import Path

from compare import write_csv

ROOT=Path("build/bank30/results/direct")
ARMS=("incremental","bank","oracle_exact","oracle_cap","legacy","bank_drop_late")


def main():
    results=[]
    meta_files = [*sorted(ROOT.glob("r*.s*.complete.json")), *sorted((ROOT/"repeat").glob("r*.s*.complete.json"))]
    for meta in meta_files:
        event=json.loads(meta.read_text())
        rate, seed = event["rate"],event["seed"]
        for arm in ARMS:
            d=json.loads((meta.parent/f"r{rate}.s{seed}.{arm}.json").read_text())
            assert event["max_vram_gib"]<=7 and event["foreign_gpu_count"]==0
            results.append(dict(run="primary" if meta.parent==ROOT else "repeat",offered_qps=rate,seed=seed,arm=arm,
                completed_qps=d["completed_qps"],mean_ms=d["mean_ms"],p99_ms=d["p99_ms"],
                mean_below_10ms=d["mean_ms"]<=10,physical_GBps=d["tier_GBps"],
                cold_wait_us_per_batch=d["cold_stall_ms_per_batch"]*1000,
                service_us_per_batch=d["service_ms_per_batch"]*1000,
                prefetch_pages_per_query=d["cold_spec_issued_per_batch"]/4,
                waste_pages_per_query=d["cold_spec_waste_per_batch"]/4,
                peak_gib=event["max_vram_gib"],gpu_checks=event["gpu_samples"]))
    write_csv(ROOT/"direct_load_points.csv",results)


if __name__=="__main__":
    main()

"""Check matched traffic, roll up per-request physical accounting and estimate the SLA crossing."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from capacity import SEEDS, latencies, capacity

RATE = 750
INCREMENTAL = "incremental"
BASE = Path("build/bank30/results")


def write_csv(path, rows):
    if rows:
        with path.open("w",newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)


def paired_ci(rows, values):
    # All appearances of the same LAION microbatch belong to the same bootstrap cluster.
    weights = np.bincount(rows, minlength=256)
    sums = np.bincount(rows, weights=values, minlength=256)
    rng = np.random.default_rng(121299)
    draw = rng.integers(0, 256, (4000, 256))
    return np.percentile(sums[draw].sum(1) / weights[draw].sum(1), [2.5,97.5])


def load(path):
    with np.load(path) as f:
        return dict(f)


def read_trials(folder, arm, rate):
    trials = []
    for seed in SEEDS:
        stem = folder/f"r{rate}.s{seed}.{arm}"
        trials.append((load(Path(str(stem)+".npz")), json.loads(Path(str(stem)+".json").read_text())))
    return trials


def compare(outdir, arms, rate=RATE):
    reference = read_trials(arms[INCREMENTAL], INCREMENTAL, rate)
    results = []
    for arm, folder in arms.items():
        trials = read_trials(folder, arm, rate)
        scale = []
        batches = []
        groups = []
        summaries = []
        for (d,m), (original,_) in zip(trials,reference,strict=True):
            for key in ("rows","arrival_ms","cap"):
                np.testing.assert_equal(d[key], original[key])
            np.testing.assert_allclose(d["drain_ms"], d["done_ms"],rtol=0,atol=1e-8)
            np.testing.assert_allclose(latencies(d["arrival_ms"],d["service_ms"]),d["done_ms"],rtol=0,atol=1e-6)
            if arm != "oracle_cap":
                np.testing.assert_equal(d["cold_spec_issued"],d["cap"])
            else:
                assert np.all(d["cold_spec_issued"] <= d["cap"])
            np.testing.assert_equal(d["raw_demand_issued"], original["raw_demand_issued"])
            assert not np.any(d["raw_spec_issued"])
            scale.append((d["arrival_ms"],d["service_ms"]))
            cut = len(d["rows"])//5
            groups.extend(d["rows"][cut:])
            saved_cold = original["cold_stall_ms"] - d["cold_stall_ms"]
            saved_service = original["service_ms"] - d["service_ms"]
            data = dict(cold_gate_us=d["cold_stall_ms"]*1e3, raw_gate_us=d["raw_stall_ms"]*1e3,
                        gain_cold_us=saved_cold*1e3, gain_service_us=saved_service*1e3,
                        additional_non_cold_us=(saved_cold-saved_service)*1e3,
                        issued_per_batch=d["cold_spec_issued"], waste_per_batch=d["cold_spec_waste"],
                        saved_waste_per_batch=original["cold_spec_waste"]-d["cold_spec_waste"],
                        saved_waste_per_query=(original["cold_spec_waste"]-d["cold_spec_waste"])/4,
                        cap_per_batch=d["cap"])
            batches.append({k:v[cut:] for k,v in data.items()})
            summaries.append(m)
        pooled = {k:np.concatenate([b[k] for b in batches]) for k in batches[0]}
        means = {k:float(v.mean()) for k,v in pooled.items()}
        counts = means["issued_per_batch"]
        point = dict(arm=arm, measured_batches=len(groups), **means, wasted_per_query=means["waste_per_batch"]/4,
                     waste_fraction=means["waste_per_batch"]/counts,
                     reference_rate=rate, completed_qps_at_reference=np.mean([m["completed_qps"] for m in summaries]),
                     mean_ms_at_reference=np.mean([m["mean_ms"] for m in summaries]),
                     physical_GBps_at_reference=np.mean([m["tier_GBps"] for m in summaries]))
        for metric in ("gain_cold_us","gain_service_us","saved_waste_per_batch"):
            a,b = paired_ci(np.array(groups),pooled[metric])
            point[metric+"_ci_low"],point[metric+"_ci_high"]=a,b
        point.update(capacity(scale, base_rate=rate, lo=350, hi=1400))
        results.append(point)
    outdir.mkdir(parents=True, exist_ok=True)
    write_csv(outdir/"policy_comparison.csv", results)
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=BASE/"archive_checks")
    p.add_argument("--data",type=Path,default=BASE)
    p.add_argument("--arms",nargs="+",default=["incremental","uniform_truth","oracle_exact","oracle_cap"])
    p.add_argument("--rate", type=int, default=RATE)
    opt=p.parse_args()
    find={a:opt.data/("truth_control" if a=="uniform_truth" else ".") for a in opt.arms}
    for row in compare(opt.out,find,opt.rate):
        print(row["arm"], *(f"{row[x]:.3f}" for x in ("gain_cold_us","gain_service_us","wasted_per_query","offered_lower","completed_qps")))

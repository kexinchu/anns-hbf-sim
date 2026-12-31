"""Print common-arrival SLO checks around the upper crossing; actual GPU service is held fixed."""
import argparse
import csv
from pathlib import Path
import numpy as np
from capacity import capacity, latencies, point

SEEDS=(12933,84519)


def rows(folder, arms, base_rate=750):
    data={}
    rates={base_rate}
    for arm in arms:
        data[arm]=[]
        for seed in SEEDS:
            p=folder/f"r{base_rate}.s{seed}.{arm}.npz"
            with np.load(p) as x:
                a=x["arrival_ms"]
                s=x["service_ms"]
                np.testing.assert_allclose(x["drain_ms"],x["done_ms"],atol=.000001,rtol=0)
                np.testing.assert_allclose(latencies(a,s),x["done_ms"],atol=.000001,rtol=0)
                data[arm].append((a,s))
        cap=capacity(data[arm],base_rate=base_rate,lo=350,hi=1400)["offered_lower"]
        rounded=int(np.floor(cap))
        rates.update(int(r) for r in (rounded-1,rounded,rounded+1,rounded+2))
    for rate in sorted(rates):
        for arm in arms:
            for seed,(a,s) in zip(SEEDS,data[arm]):
                p=point(a,s,rate,base_rate)
                yield dict(offered_qps=rate,seed=seed,arm=arm,mean_target_met=p["mean_ms"]<=10,
                           mean_ms=p["mean_ms"],p99_ms=p["p99_ms"],completed_qps=p["completed_qps"])


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dir",type=Path,default=Path("build/bank30/results/paired"))
    p.add_argument("--base-rate",type=int,default=750)
    p.add_argument("--arms",nargs="+",default=["incremental","score","bank","oracle_exact","oracle_cap"])
    args=p.parse_args()
    results=list(rows(args.dir,args.arms,args.base_rate))
    with (args.dir/"rate_checks.csv").open("w") as f:
        dst=csv.DictWriter(f,fieldnames=list(results[0]))
        dst.writeheader()
        dst.writerows(results)


if __name__=="__main__":main()

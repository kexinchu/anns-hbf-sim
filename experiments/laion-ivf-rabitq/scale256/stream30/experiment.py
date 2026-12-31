"""Open-arrival SLA and physical-traffic comparison with a common LAION 30M trace."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np

import media
import workload

OUT = Path("build/stream30/results")
FIG = Path(__file__).resolve().parents[1]/"figure"
SEEDS = (12933, 84519)
TYPES = ("cold", "raw")
COUNTERS = ("spec_issued", "spec_waste", "need_cached", "need_inflight", "need_miss",
            "queued_cancelled", "demand_issued")


def arrivals(b, rate, seed, nr, seconds=8.):
    n = max(8, round(rate*seconds/b))
    ts = np.random.default_rng(seed).exponential(1000/rate, n*b).cumsum().reshape(n,b)
    rows = np.random.default_rng(np.random.SeedSequence([seed,4096])).integers(0,nr,n,dtype="i4")
    return ts, rows


def fcfs(service, ts, rows):
    work = service[rows].cumsum()
    done = work + np.maximum.accumulate(ts[:,-1] - np.r_[0.,work[:-1]])
    cut = len(rows)//5
    delay = done[cut:] - ts[cut:].mean(1)
    start = ts[cut-1,-1]
    span = done[-1] - start
    qps = delay.size*ts.shape[1]*1000/span
    realized = delay.size*ts.shape[1]*1000/(ts[-1,-1]-start)
    worst = max(delay.mean(), delay[len(delay)//2:].mean())
    return dict(mean_ms=delay.mean(),late_mean_ms=delay[len(delay)//2:].mean(),
                completed_qps=qps,passed=bool(worst<=10 and qps>=.975*realized))


def write_table(path, rows):
    if not rows:
        return
    temp = path.with_suffix(".tmp")
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with temp.open("w",newline="") as f:
        out=csv.DictWriter(f,fieldnames=keys)
        out.writeheader()
        out.writerows(rows)
    temp.replace(path)


def physical_trial(data, b, slots, spec, budget, rate, seed):
    ts, rows = arrivals(b,rate,seed,len(data["gpu_ms"]))
    out = media.run(data["prepared"],ts,rows,slots,prefetch=spec,page_budget=budget)
    keep = {k:v for k,v in out.items() if np.isscalar(v)}
    for t in TYPES:
        for c in COUNTERS:
            key = t+"_"+c
            keep[key+"_per_q"] = out[key]/out["measured_queries"]
    keep["useful_pages_per_q"] = sum(keep[f"{t}_need_{c}_per_q"] for t in TYPES for c in ("cached","inflight","miss"))
    keep["spec_pages_per_q"] = sum(keep[t+"_spec_issued_per_q"] for t in TYPES)
    keep["wasted_pages_per_q"] = sum(keep[t+"_spec_waste_per_q"] for t in TYPES)
    keep["waste_pct_of_issued_prefetch"] = 100*keep["wasted_pages_per_q"]/max(1e-12,keep["spec_pages_per_q"])
    keep["waste_pct_of_all_reads"] = 100*keep["wasted_pages_per_q"]/(keep["useful_pages_per_q"]+keep["wasted_pages_per_q"])
    keep["offered_qps"], keep["seed"] = rate, seed
    return keep


def average(pair):
    keys = ("completed_qps","mean_ms","p99_ms","tier_GBps","active_GBps","gpu_busy","media_busy",
            "outstanding_mean","useful_pages_per_q","spec_pages_per_q","wasted_pages_per_q",
            "waste_pct_of_issued_prefetch","waste_pct_of_all_reads",
            *(f"{t}_{c}_per_q" for t in TYPES for c in COUNTERS))
    return dict(**{k:mean(float(r[k]) for r in pair) for k in keys},
                passed=all(r["passed"] for r in pair),
                worst_mean_window_ms=max(max(r["mean_ms"],r["late_mean_ms"]) for r in pair),
                max_pages_buffered=max(r["buffer_peak_pages"] for r in pair))


def measure(b,chunk,policy,step,stable=False):
    item=workload.load(b,chunk,policy)
    gpu=np.asarray(item["gpu_ms"])
    assert gpu.shape[0]==1024//b and float(item["recall"])==.965625
    indices=np.arange(len(gpu))
    recall=float(item["recall"])
    if stable:
        assert b==4
        indices=np.load("build/stream30/workload/stable_b4.npy")
        info=json.loads(Path("build/stream30/workload/stable_b4.json").read_text())
        assert info["kept_queries"]==len(indices)*b
        recall=info["recall"]
    gpu=gpu[indices]
    d=media.prepare(gpu,[item["spec"][r] for r in indices],[item["needs"][r] for r in indices])
    data=dict(gpu_ms=gpu,prepared=d)
    prefetch=policy not in ("monolithic","wait")
    budget=int(item["budget_pages"])
    extra=max(0,budget*4096-int(item["stage_reserved_bytes"]))
    budget_gib=float(item["peak_gib"])+(extra+int(item["slot_metadata_bytes"])+32*budget)/2**30
    assert budget_gib<=7 and budget>0
    isolated=media.isolate(d,prefetch=prefetch,page_budget=budget)
    service=np.asarray(isolated["service_ms"])
    no_tail=bool(isolated["no_tail"])
    prefix=dict(b=b,chunk=chunk,policy=policy,slots=1,
                population="stable" if stable else "full",original_queries=len(indices)*b)
    lattice=[]
    base=1000*b/service.mean()
    for rate in range(step,int(base*1.08)+step+1,step):
        for seed in SEEDS:
            ts,rows=arrivals(b,rate,seed,len(gpu))
            lattice.append(dict(**prefix,offered_qps=rate,seed=seed,fcfs_exact=no_tail,
                                **fcfs(service,ts,rows)))
    both=[k for k in sorted({x["offered_qps"] for x in lattice},reverse=True)
          if all(x["passed"] for x in lattice if x["offered_qps"]==k)]
    start=both[0] if both else min({x["offered_qps"] for x in lattice},
                                  key=lambda k:max(x["mean_ms"] for x in lattice if x["offered_qps"]==k))
    trials={}
    def test(rate):
        if rate not in trials and rate>0:
            trials[rate]=[dict(**prefix,**physical_trial(data,b,1,prefetch,budget,rate,seed)) for seed in SEEDS]
            for r in trials[rate]:
                _,rows=arrivals(b,rate,r['seed'],len(gpu))
                observed=item["candidate_hints"][indices[rows[len(rows)//5:]]]
                for key,value in zip(item["hint_fields"],observed.mean(0)/b):
                    r["hint_"+key+"_per_q"]=value
                if prefetch:
                    replaced=sum(r["hint_"+key+"_per_q"] for key in ("cold_replaced","raw_replaced","raw_longrank_rejected"))
                    assert abs(r["wasted_pages_per_q"]-replaced)<1e-8 or r["raw_queued_cancelled_per_q"]+r["cold_queued_cancelled_per_q"]>0
        return rate in trials and all(t["passed"] for t in trials[rate])
    test(start)
    if no_tail:
        assert test(start)==bool(both), (policy,chunk,start,trials[start])
        for t in trials[start]:
            ref=next(x for x in lattice if x['offered_qps']==start and x['seed']==t['seed'])
            assert abs(ref['mean_ms']-t['mean_ms'])<.002
    else:
        # A prior batch's unread speculation can continue beyond response. Follow
        # actual shared-hardware outcomes in both directions around the FCFS hint.
        if test(start):
            while test(start+step):
                start+=step
        else:
            while start>step and not test(start):
                start-=step
    test(start+step)
    for rate in (400,600,720):
        test(rate)
    good=[r for r,p in trials.items() if all(t["passed"] for t in p)]
    best=max(good) if good else min(trials,key=lambda r:max(t["mean_ms"] for t in trials[r]))
    row=dict(**prefix,offered_qps=best,**average(trials[best]),isolated_mean_ms=service.mean(),
             gpu_sw_ms=gpu.sum(1).mean(),hbf_exposed_ms=(service-gpu.sum(1)).mean(),
             scan_ms=np.asarray(item["scan_ms"])[indices].sum(1).mean(),
             planning_ms=np.asarray(item["planning_ms"])[indices].sum(1).mean(),
             peak_gib=float(item["peak_gib"]),budget_gib=budget_gib,budget_pages=budget,
             recall=recall,
             no_tail=no_tail,measurement=str(item.get("measurement","")))
    for key in item["hint_fields"]:
        col="hint_"+key+"_per_q"
        row[col]=mean(t[col] for t in trials[best])
    print(chunk,policy,best,round(row['completed_qps'],2),round(row['mean_ms'],3),
          round(row['tier_GBps'],3),round(row['wasted_pages_per_q'],3),flush=True)
    tag=("stable." if stable else "")+f"b{b}.chunk{chunk}.{policy}"
    write_table(OUT/f"{tag}.grid.csv",lattice)
    write_table(OUT/f"{tag}.trials.csv",[r for pair in trials.values() for r in pair])
    write_table(OUT/f"{tag}.point.csv",[row])


def publish():
    for ext, name in (("point","stream30_points"),("trials","stream30_trials"),("grid","stream30_rate_grid")):
        rows=[]
        for f in sorted(OUT.glob(f"*.{ext}.csv")):
            with f.open() as src:
                rows.extend(csv.DictReader(src))
        write_table(FIG/(name+".csv"),rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--chunk",type=int,default=120)
    p.add_argument("--policies",nargs="+",default=["wait","early","half","last"])
    p.add_argument("--step",type=int,default=5)
    p.add_argument("--publish",action="store_true")
    p.add_argument("--stable",action="store_true")
    args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.publish:
        publish()
    else:
        for mode in args.policies:
            measure(args.batch,args.chunk,mode,args.step,args.stable)

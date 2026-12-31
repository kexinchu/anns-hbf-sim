"""At QD256, deliberately co-issue cold codes and raw vectors from different batches."""
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

from replay import HERE, OUT, FIG, SEEDS, run, save, write_csv, mean

QD=256
TRAIN_SEED=7017


def train(config):
    b,w,rate=config
    r=run(b,QD,w,rate,TRAIN_SEED,3.,3)
    return dict(b=b,w=w,rate=rate,passed=r["passed"],mean_ms=r["mean_ms"])


def point(b,w,rate):
    trials=[run(b,QD,w,rate,seed,8.,3) for seed in SEEDS]
    return dict(b=b,w=w,rate=rate,passed=all(t["passed"] for t in trials),trials=trials)


def confirm(config):
    b,w,pred=config
    trials=[]
    # Begin above the best independent training rate. Resolve to 10 offered QPS.
    for rate in range(pred+30,max(10,pred-110),-10):
        test=point(b,w,rate)
        trials.append(test)
        if test["passed"]:
            break
    if not trials[-1]["passed"]:
        return trials
    if len(trials)==1:
        for rate in range(pred+40,pred+150,10):
            test=point(b,w,rate)
            trials.append(test)
            if not test["passed"]:break
    return trials


def main():
    subprocess.run(["g++","-std=c++17","-O3","-Wall","-Wextra","-Werror","-fPIC","-shared",
                    str(HERE/"shared.cpp"),"-o",str(OUT/"shared_gate.so")],check=True)
    # Pair at the fixed high-QD B4 natural operating point, same requests and clock.
    rows=[]
    for seed in SEEDS:
        pair=[dict(comparison="equal offered load",**run(4,QD,4,682.9,seed,8.,mode)) for mode in (0,3)]
        assert pair[0]["code_pages_q"]==pair[1]["code_pages_q"] and pair[0]["raw_pages_q"]==pair[1]["raw_pages_q"]
        assert pair[0]["simultaneous_code_raw"]==0 and pair[1]["simultaneous_code_raw"]>0
        rows.extend(pair)
    write_csv(FIG/"hbf30_paired_trials.csv",rows)
    # B16 has >11ms mean isolated service before queueing. Include B8 in the
    # training sweep, even though its no-queue service + batch fill already exceeds 10ms.
    grids={1:range(320,471,25),2:range(430,661,20),4:range(500,791,20),8:range(650,1051,40)}
    configs=[(b,w,r) for b,rates in grids.items() for w in (2,4) for r in rates]
    with ThreadPoolExecutor(3) as pool:
        screened=list(pool.map(train,configs))
        save(OUT/"paired_screen.json",screened)
        choices=[]
        for b in grids:
            for w in (2,4):
                eligible=[t["rate"] for t in screened if t["b"]==b and t["w"]==w and t["passed"]]
                if eligible:choices.append((b,w,int(round(max(eligible)/10)*10)))
        eligible_groups=set(b for b,_,_ in choices)
        assert {2,4}.issubset(eligible_groups)
        # B1's measured GPU-only ceiling is 475 QPS. Higher trained B2/B4
        # rates already exceed this. Keep every competitive batch/slot setting.
        selected=[c for c in choices if c[2]>=max(x[2] for x in choices)-90]
        runs=[p for group in pool.map(confirm,selected) for p in group]
    best=max((r for r in runs if r["passed"]),key=lambda r:mean(t["completed_qps"] for t in r["trials"]))
    save(OUT/"paired_confirm.json",dict(timeout_ms=2,training=choices,tested_configs=selected,attempts=runs,best=best))
    rows.extend(dict(comparison="paired qualified peak",**t) for t in best["trials"])
    # Same selected envelope with natural and zero media, to distinguish response
    # effects at this operating point from the admitted offered workload.
    for seed in SEEDS:
        for mode,label in ((0,"natural at paired peak"),(2,"zero at paired peak")):
            rows.append(dict(comparison=label,**run(best["b"],QD,best["w"],best["rate"],seed,8.,mode)))
    write_csv(FIG/"hbf30_paired_trials.csv",rows)
    print("best",best["b"],best["w"],best["rate"],
          {k:round(mean(t[k] for t in best["trials"]),5) for k in ("completed_qps","mean_ms","p99_ms","overlap_within_media","simultaneous_code_raw","code_pages_q","raw_pages_q")})


if __name__=="__main__":
    main()

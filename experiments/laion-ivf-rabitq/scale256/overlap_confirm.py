"""Resume the independent confirmations selected in the 30M supplemental grid."""
import ast
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from nvme_overlap import Slot, execute, MissedMean, factory, TRACE
from reader import process_reads

OUT=Path("build/strongpipe")
P=OUT/"30m.extra.json"
SEEDS=(12933,84519)

def saved_screens():
    rows=[]
    for line in (OUT/"30-extra.log").read_text().splitlines():
        m=re.fullmatch(r"30 (\d+) (\d+) (\[.*\]) (True|False)",line)
        if m:rows.append(dict(workers=int(m[1]),rounded_rate=int(m[2]),
                         rounded_seed_means_ms=ast.literal_eval(m[3]),passed=m[4]=="True"))
    return rows

def stats():
    dev=list(map(int,Path("/sys/block/nvme1n1/stat").read_text().split()))
    return np.array([dev[2]*512,dev[6]*512,process_reads(),dev[0],dev[3],dev[9]])

def counters(delta,elapsed):
    return dict(device_read_MBps=delta[0]/(elapsed*1000),device_write_MBps=delta[1]/(elapsed*1000),
               process_read_MBps=delta[2]/(elapsed*1000),device_mean_read_await_ms=delta[4]/max(delta[3],1),
               device_busy_fraction=delta[5]/elapsed)

def run():
    out=dict(n=30,screen=saved_screens(),screen_detail="Rounded stdout from 27 completed short-screen configurations",
             status="pending independent check",confirmation=[],best=None,matched80=None)
    P.write_text(json.dumps(out,indent=2))
    ep=factory(30);ep.mode="nvme"
    raw=json.loads(Path("build/strongnvme/30m.b1.service.json").read_text())
    sizes=np.asarray(raw["code_bytes"])+raw["raw_bytes"]
    answers=np.load(TRACE/"30m.strict.answers.npy")
    depth=json.loads(Path("build/strongnvme/30m.tune.json").read_text())["selected"]
    slots=[Slot(30,depth["raw"]) for _ in range(8)]
    with ThreadPoolExecutor(8) as pool:
        execute(ep,pool,slots[:4],range(256,260))
        s0=stats();t0=time.perf_counter_ns()
        test=execute(ep,pool,slots[:4],range(260,284))
        span=(time.perf_counter_ns()-t0)/1e6
        assert np.array_equal(np.sort(np.stack([t[1] for t in test])),np.sort(answers[4:28]))
        assert np.array_equal([t[2] for t in test],sizes[4:28])
        out["preflight"]=dict(request_MBps=sizes[4:28].sum()/span/1000,elapsed_ms=span,**counters(stats()-s0,span))
        if out["preflight"]["request_MBps"]<20:
            out["status"]="abnormal device service; confirmation deferred"
            P.write_text(json.dumps(out,indent=2))
            print(out["status"],out["preflight"],flush=True)
            return
        def live(w,rate,seed,matched=False):
            rng=np.random.default_rng(seed)
            n=max(128,round(rate*8));trim=n//5
            stamps=rng.exponential(1000/rate,n).cumsum()
            rows=rng.integers(0,1024,n)
            if matched:stamps*=sizes[rows[trim:]].sum()/80000/(stamps[-1]-stamps[trim-1])
            s0=stats();t0=time.perf_counter_ns()
            try:
                result=execute(ep,pool,slots[:w],rows+256,stamps,certify_after=None if matched else trim)
            except MissedMean as fail:
                elapsed=(time.perf_counter_ns()-t0)/1e6
                return dict(seed=seed,passed=False,aborted=True,lower_bound_mean_ms=fail.args[0],
                            elapsed_ms=elapsed,**counters(stats()-s0,elapsed))
            elapsed=(time.perf_counter_ns()-t0)/1e6;io=stats()-s0
            ends=np.array([t[0] for t in result]);bytes_read=np.array([t[2] for t in result])
            assert np.array_equal(np.sort(np.stack([t[1] for t in result])),np.sort(answers[rows]))
            assert np.array_equal(bytes_read,sizes[rows]) and io[2]>=bytes_read.sum()
            window=ends.max()-stamps[trim-1];lat=ends[trim:]-stamps[trim:]
            qps=1000*len(lat)/window;offered=1000*len(lat)/(stamps[-1]-stamps[trim-1])
            late=lat[len(lat)//2:].mean()
            return dict(seed=seed,passed=bool(max(late,lat.mean())<=10 and qps>=.975*offered),
                        lat_ms=lat.mean(),late_mean_ms=late,completed_qps=qps,realized_offered_qps=offered,
                        tier_MBps=bytes_read[trim:].sum()/(window*1000),**counters(io,elapsed))
        def set_depth(w,shared):
            # GPU list refinement can overlap with up to W-1 other raw reads.
            # Give it one slot's allocation to bound total direct-read depth.
            raw=max(8,depth["raw"]//w) if shared else depth["raw"]
            code=max(8,depth["code"]//w) if shared else depth["code"]
            ep.reader.depth(code)
            for slot in slots[:w]:
                slot.disk.depth(raw)
            return dict(policy="shared" if shared else "per_slot",raw=raw,code=code)
        for w,rate,shared in ((8,105.,True),(2,75.,False),(8,105.,False),(2,75.,True)):
            qd=set_depth(w,shared)
            trials=[live(w,rate,seed) for seed in SEEDS]
            entry=dict(b=1,workers=w,rate=rate,qd=qd,trials=trials,passed=all(t["passed"] for t in trials))
            out["confirmation"].append(entry)
            P.write_text(json.dumps(out,indent=2))
            print("confirmation",entry,flush=True)
        good=[e for e in out["confirmation"] if e["passed"]]
        out["best"]=max(good,key=lambda e:np.mean([t["completed_qps"] for t in e["trials"]])) if good else None
        if good:
            w=out["best"]["workers"]
            qd=set_depth(w,out["best"]["qd"]["policy"]=="shared")
            out["matched80"]={"workers":w,"qd":qd,"trials":[live(w,80e6/sizes.mean(),seed,True) for seed in SEEDS]}
    out["status"]="completed";ep.memory();out["peak"]=ep.peak/2**30
    P.write_text(json.dumps(out,indent=2))
    path=OUT/"30m.load.json";orig=json.loads(path.read_text())
    if out["best"] and (not orig["best"] or np.mean([t["completed_qps"] for t in out["best"]["trials"]])>
                         np.mean([t["completed_qps"] for t in orig["best"]["trials"]])):
        orig["previous_best"]=orig["best"];orig["previous_matched80"]=orig["matched80"]
        orig["best"]=out["best"];orig["matched80"]=out["matched80"]
    orig["supplement_file"]=P.name;orig["peak"]=max(orig["peak"],out["peak"])
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(orig,indent=2));tmp.replace(path)
    for s in slots:s.disk.close()

if __name__=="__main__":run()

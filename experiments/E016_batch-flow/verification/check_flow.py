"""T036. Rebuild schedules from archived GPU measurements, then compare all output rows."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys
import time
import numpy as np
from check_gpu import E, CFG, WINDOWS, RUN, load_run, npz, worksets, peak, sha
from clock import Clock, schedule


def close(x,y):
    np.testing.assert_allclose(x,y,rtol=0.,atol=1.e-7)


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def expected(d,fixed,idx,w,b,kind,t):
    charge=.010*(w>1)
    first=d["route1"]+d["map1"]+d["sq1"]
    second=d["route2"]+d["map2"]+d["sq2"]
    calc=first+second+charge+d["cq"]+d["score"]*(.5 if kind=="half_score" else 1.)
    work=calc[idx].sum()
    elapsed=t[:,-1,7].sum()
    idle=elapsed-work
    close(idle,t[:,:,8].sum())
    assert idle>=-1.e-7
    lat=t[:,:,7]-t[:,:,0]
    ram=peak(d,fixed,idx,w)
    reason={(False,False):"ok",(True,False):"memory",(False,True):"mean",(True,True):"memory+mean"}[(ram>7,lat.mean()>10)]
    name=kind if kind!="bulk" else ("serial" if w==1 else "prefetch")
    release=t[:,:,2 if kind=="early" else 0 if kind=="oracle" else 3]
    return dict(status=reason,method=name,vram_gib=ram,qps=2048000/elapsed,mean_ms=lat.mean(),p99_ms=np.quantile(lat,.99),
        recall=19470/20480,useful_gbs=1024*d["distinct"][idx].sum()/elapsed/1.e6,wire_gbs=4096*d["n"][idx].sum()/elapsed/1.e6,
        gpu_ms=work/idx.size,exposed_ms=idle/idx.size,gpu_ceiling_qps=2048000/work,idle_pct=idle*100/elapsed,
        media_busy_after_last_ms=np.maximum(0.,t[:,:,5]-t[:,:,3]).mean(),media_queue_ms=(t[:,:,4]-release).mean(),
        qps0=1024000/t[0,-1,7],qps1=1024000/t[1,-1,7],mean0=lat[0].mean(),mean1=lat[1].mean(),
        run0_ms=t[0,-1,7],run1_ms=t[1,-1,7])


def phase_summary(idx,d):
    field=lambda col:d[col][idx]
    r=field("route1")+field("route2")
    m=field("map1")+field("map2")
    s=field("sq1")+field("sq2")
    return dict(queries=2048,recall=19470/20480,live_set_diff=field("diff").sum(),live_diff_rate=field("diff").mean()*idx.size/2048,
        pages_q=field("n").sum()/2048,unique_q=field("distinct").sum()/2048,peak_pages=field("n").max(),
        route_ms=r.mean(),map_ms=m.mean(),sq_ms=s.mean(),cq_ms=field("cq").mean(),score_ms=field("score").mean(),
        first_ms=(field("route1")+field("map1")+field("sq1")).mean(),last_ms=(r+m+s).mean(),
        first_share=field("first").sum()/field("n").sum())


def rebuild():
    assert [CFG[k] for k in ("qd","banks","channels","sense_us","receive_gbs","link_gbs","control_us","mean_ms")]==[20000,20000,16,20,3000,3072,10,10]
    assert json.loads((RUN/"run.json").read_text())["status"]=="completed"
    z,d,p=load_run()
    dclock=Clock(p,d)
    trajectories={}
    results={}
    stages={}
    for b,split,idx in worksets(d):
        stages[b,split]=phase_summary(idx,d)
        for kind in (("early","delay") if split else ("bulk","oracle","half_score")):
            for w in WINDOWS:
                line=schedule(idx,dclock,kind,w)
                trajectories[f"{kind}_b{b}_w{w}"]=line
                results[kind,b,w]=expected(d,z["fixed_buffers"],idx,w,b,kind,line)
        print("replayed",b,split,"clock calls",len(dclock.cache),flush=True)
    print("Replayed",dclock.submit,"page events with T035; heap samples",len(dclock.seen),dclock.heap_pages,"pages",flush=True)
    return trajectories,results,stages


def check_cells(estimated,record):
    for field,value in estimated.items():
        if isinstance(value,str):
            assert record[field]==value,(field,value,record[field])
        else:
            close(float(record[field]),value)


def compare(flow,curves,res,stages):
    run=json.loads((flow/"run.json").read_text())
    assert run["status"]=="completed" and run["exit_code"]==0
    assert run["source_versions"]["git"]=="c58dd196480cca6343c08d92487a59fa3953a584"
    for src in (run["source_versions"].get("sha256",{}),run.get("raw_sha256",{}),json.loads((flow/"raw/inputs.json").read_text())):
        if isinstance(src,dict):
            for path,h in src.items():
                assert sha(path)==h,path
    raw=flow/"raw"
    out=npz(raw/"timelines.npz")
    assert list(out.pop("columns"))=="admit start first last media_start media_done score_start done idle".split()
    assert len(out)==len(curves)==264
    total=0
    err=0.
    for name,v in curves.items():
        close(v,out[name])
        err=max(err,np.max(np.abs(v-out[name])))
        total+=v.size
    print("Time fields",total,"max residual ms",err)
    phases=rows(raw/"stages.csv")
    assert len(phases)==len(stages)==13
    for row in phases:
        check_cells(stages.pop((int(row["b"]),int(row["split"]))),row)
    records=rows(raw/"policies.csv")
    assert len(records)==len(res)
    seen=set()
    for row in records:
        k=(row["kind"],int(row["b"]),int(row["w"]))
        assert k not in seen
        seen.add(k)
        check_cells(res[k],row)
    assert seen==set(res)
    print("All stage and policy rows matched",flush=True)
    print("All scenarios",Counter(r["status"] for r in res.values()),flush=True)
    print("Main scenarios",Counter(r["status"] for k,r in res.items() if k[0] in ("bulk","early")),flush=True)
    best={}
    for method in ("serial","prefetch","early","delay","oracle","half_score"):
        arms=[(key,r) for key,r in res.items() if r["method"]==method and r["status"]=="ok"]
        k,r=max(arms,key=lambda x:x[1]["qps"])
        best[method]=r
        print("best",k,"qps",round(r["qps"],4),"mean",round(r["mean_ms"],5),"P99",round(r["p99_ms"],5),
              "GiB",round(r["vram_gib"],5),"idle_ms",round(r["exposed_ms"],6),"passes",r["qps0"],r["qps1"])
        if method in ("serial","prefetch","early"):
            for j in (0,1):
                eligible=[(idx,obs) for idx,obs in res.items() if obs["method"]==method and
                          obs["vram_gib"]<=7 and obs[f"mean{j}"]<=10]
                winner,point=max(eligible,key=lambda x:x[1][f"qps{j}"])
                print("individual pass",j,method,winner,point[f"qps{j}"],"pooled winner mean",r[f"mean{j}"])
        if method=="early":
            late=res["delay",k[1],k[2]]
            print("same split, early vs delayed QPS ratio",r["qps"]/late["qps"],
                  "exposed us saved",(late["exposed_ms"]-r["exposed_ms"])*1000)
    print("H018",best["prefetch"]["qps"]/best["serial"]["qps"],"H019",best["early"]["qps"]/best["prefetch"]["qps"])
    for method in ("serial","prefetch","early"):
        unsat=[(key,r) for key,r in res.items() if r["method"]==method and r["status"]!="ok"]
        if unsat:
            k,r=max(unsat,key=lambda x:x[1]["qps"])
            print("excluded",method,k,r["status"],r["vram_gib"],r["mean_ms"],r["qps"])


if __name__=="__main__":
    flow=E/"results/flow-001"
    data=rebuild()
    if "--wait" in sys.argv:
        for _ in range(120):
            try:
                status=json.loads((flow/"run.json").read_text())["status"]
                if status=="completed":
                    break
                if status in ("invalid","failed"):
                    raise RuntimeError(status)
            except (json.JSONDecodeError,FileNotFoundError):
                pass
            time.sleep(5)
    compare(flow,*data)

"""E014 T031. Independent wall-time event simulation with receiver work in bytes."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

EXP=Path("experiments/E014_delivery-prefetch")
BUS=256.032e6
ORDERS={"ideal":0.,"zero":0.,"quarter":.25,"half":.5,"full":1.,"exclusive":1.}
SP=Path("build/tier30/spann")


def eq(a,b,tol=1.e-8):
    np.testing.assert_allclose(a,b,rtol=0.,atol=tol)


def load(path):
    with np.load(path) as z:
        return dict(z)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def source(name,trace,records):
    base=Path("experiments")/name
    run=base/"results/paired-001"
    meta=json.loads((run/"run.json").read_text())
    assert meta["status"]=="completed" and meta["exit_code"]==0
    p=run/"raw/batches.npz"
    assert digest(p)==meta["raw_sha256"][str(p)]
    raw=load(p)
    saved=load(base/"analysis/stages.npz")
    cols=list(raw["columns"])
    # Reconstruct canonical trace order via integer indexing independent of analysis/stages.npz.
    indices=np.full((len(raw["arms"]),512),-1,dtype=np.int64)
    for j,row in enumerate(raw["data"]):
        arm,i=int(row[cols.index("arm")]),int(row[cols.index("trace_index")])
        assert indices[arm,i]==-1
        indices[arm,i]=j
    assert (indices>=0).all()
    field={col:v[indices] for col,v in zip(cols,raw["data"].T)}
    assert (raw["ids"][indices]==trace["answers"].reshape(512,4,10)).all()
    assert (field["route_ms"]==trace["data"][:,3]).all()
    assert (field["hits"]==trace["data"][:,2]).all()
    wire=field["chunks"]*1024 if "chunks" in field else field["pages"]*4096
    data=dict(pre=field["route_ms"]+field["map_ms"]+field["sq_ms"],
              post=field["cq_ms"]+field["score_ms"],useful=field["distinct_ids"]*1024,
              pages=field["pages"],peak=field["peak_bytes"].max(),wire=wire,
              media=raw["media_ms"][indices],depths=raw["depths"],arms=raw["arms"])
    for key,v in data.items():
        np.testing.assert_array_equal(saved[key],v)
    np.testing.assert_array_equal(data["depths"],[512,4096,20000])
    assert np.all(data["wire"]>=data["useful"]) and np.all(data["wire"]<=data["pages"]*4096)
    if "mask0" in data["arms"]:
        j=list(data["arms"]).index("mask0")
        assert np.array_equal(data["wire"][j],data["useful"][j])
    peak_rate=(wire[:,:,None]/data["media"][:,:,1]).max()/1e6
    pressure=(records*1024/data["post"]/BUS)
    print(name,"verified",indices.size,"observations. Rx peak GB/s",peak_rate,
          "pressure peak",pressure.max(),"clipped",np.count_nonzero(pressure>1),flush=True)
    assert peak_rate<=BUS/1e6
    return data


def simulate(pre,post,wire,solo,score_bytes,w,mode):
    # CPU and GPU serialized together. A receiver completion can precede
    # the end of a running GPU operation but cannot preempt that operation.
    line=np.full((len(pre),7),np.nan)
    idle_cap=wire/solo
    charge=0. if w==1 else .010
    score_load=np.minimum(BUS,score_bytes/post)
    if mode=="ideal":
        score_load[:]=0
    elif mode=="exclusive":
        score_load[:]=BUS
    control=ORDERS[mode]*BUS
    for start in (0,256):
        t=0.
        active=None
        pending=None
        emitted=landed=retired=start
        limit=start+256
        while retired<limit:
            if active is None:
                if retired<landed:
                    active="score"
                    gpu_end=t+post[retired]
                    vram=score_load[retired]
                    line[retired,5]=t
                elif emitted<min(limit,retired+w):
                    active="route"
                    gpu_end=t+pre[emitted]+charge
                    vram=control
                    line[emitted,:2]=[0 if emitted<start+w else line[emitted-w,6],t]
                else:
                    gpu_end=float("inf")
                    vram=0.
            if pending is None and landed<emitted:
                pending=wire[landed]
                line[landed,3]=t
            rate=0. if pending is None else min(idle_cap[landed],BUS-vram)
            rx_end=t+pending/rate if rate>0 else float("inf")
            nxt=min(gpu_end,rx_end)
            assert nxt>=t and np.isfinite(nxt)
            if pending is not None:
                pending-=(nxt-t)*rate
            t=nxt
            if t==rx_end:
                assert abs(pending)<.01
                line[landed,4]=t
                pending=None
                landed+=1
            if t==gpu_end:
                if active=="score":
                    line[retired,6]=t
                    retired+=1
                else:
                    line[emitted,2]=t
                    emitted+=1
                active=None
        assert emitted==landed==limit and pending is None
    assert np.isfinite(line).all() and np.all(np.diff(line,axis=1)>=-1e-9)
    assert np.all(line[:,4]-line[:,3]>=solo-1.e-8)
    for block in line.reshape(2,256,7):
        eq(block[:w,0],0)
        eq(block[w:,0],block[:-w,6])
        assert (block[1:,3]>=block[:-1,4]).all()
    return line,score_load.mean()/BUS


def main(run_id):
    root=EXP/"results"/run_id
    run=json.loads((root/"run.json").read_text())
    assert run["status"]=="completed" and run["exit_code"]==0
    assert run["source_versions"]["git"]=="c58dd196480cca6343c08d92487a59fa3953a584"
    raw=root/"raw"
    checks={**run["source_versions"]["sha256"],**run["raw_sha256"],**json.loads((raw/"inputs.json").read_text())}
    for path,h in checks.items():
        assert h==digest(path),path
    print("verified",len(checks),"source, raw and input hashes",flush=True)
    trace=load(SP/"staged/p35.npz")
    counts=load(SP/"directory.npz")["counts"]
    records=(counts[trace["selected_heads"]]*trace["active"]).reshape(512,-1).sum(axis=1)
    np.testing.assert_array_equal(records,trace["data"][:,9])
    gt=np.load("build/laion-ivf/scale/data/30m.gt.npy")[256:1280]
    hits=(trace["answers"].reshape(2,1024,10,1)==gt[None,:,None,:]).any(-1)
    assert hits.sum()==19470 and np.array_equal(hits.reshape(512,40).sum(1),trace["data"][:,2])
    inputs={s[:4]:source(s,trace,records) for s in ["E011_gpu-delivery","E013_selective-return"]}
    metadata=load(raw/"timelines.npz")
    assert list(metadata.pop("fields"))==["admit","prestart","published","receiving","landed","scoring","done"]
    with (raw/"policies.csv").open() as f:
        lines=list(csv.DictReader(f))
    assert len(metadata)==90 and len(lines)==540
    seen=set()
    qps={}
    sample={}
    for row in lines:
        src=row["source"]
        arm=row["arm"]
        mode=row["pressure"]
        w,qd=map(int,(row["window"],row["qd"]))
        key=(src,arm,qd,w,mode)
        assert key not in seen and w in (1,2,4)
        seen.add(key)
        data=inputs[src]
        j=list(data["arms"]).index(arm)
        k=list(data["depths"]).index(qd)
        pre,post,wire,pages,useful=(data[k][j] for k in ("pre","post","wire","pages","useful"))
        solo=data["media"][j,:,1,k]
        t,average=simulate(pre,post,wire,solo,records*1024,w,mode)
        if mode=="quarter":
            eq(t,metadata.pop("_".join(map(str,key))))
        if w==1:
            eq(t[:,6]-t[:,0],pre+solo+post)
        wall=t[255,6]+t[511,6]
        if mode=="exclusive":
            eq(wall,np.sum(pre+solo+post+(.010 if w!=1 else 0.)))
        gpu=np.sum(pre+post+(.010 if w!=1 else 0.))
        assert wall>=gpu-1e-8
        busy=(t[:,4]-t[:,3]).sum()
        lat=t[:,6]-t[:,0]
        m=(data["peak"]+(w-1)*(int(pages.max())*4124+36000000+8*2**20))/2**30
        assert (row["valid"]=="True")==bool(m<=7)
        ref=dict(qps=2048000/wall,ratio=(pre+post+solo).sum()/wall,mean_ms=lat.mean(),
                 p99_ms=np.quantile(lat,.99),mean_pre_ms=pre.mean()+(.010 if w!=1 else 0.),
                 mean_post_ms=post.mean(),mean_score_share=average,rx_busy_gbs=wire.sum()/busy/1e6,
                 rx_util=busy/wall,e2e_gbs=wire.sum()/wall/1e6,useful_gbs=useful.sum()/wall/1e6,
                 link_fraction=wire.sum()/wall/1e6/3072,vram_gib=m,
                 qps0=1024000/t[255,6],qps1=1024000/t[511,6])
        for field,value in ref.items():
            eq(value,float(row[field]))
        qps[key]=ref["qps"]
        if (src,arm,qd,w)==("E011","copy20",20000,2) and mode in ("ideal","zero"):
            # Sort all GPU actions by start time, expose when extra receiver
            # delay changes the greedy choice of score vs route.
            jobs=[(float(start),float(end),job,i) for i,batch in enumerate(t[:256])
                  for start,end,job in [(batch[1],batch[2],"issue"),(batch[5],batch[6],"score")]]
            sample[mode]=(sorted(jobs),1e3*(wall-gpu)/512)
        if src=="E011" and arm=="single" and qd==20000 and (w==2 or mode=="quarter"):
            print(key,"QPS %.3f ratio %.6f P99 %.6f ms, mean %.6f ms, peak %.6f GiB, prequeue %.3f us"%(
                ref["qps"],ref["ratio"],ref["p99_ms"],ref["mean_ms"],m,(t[:,1]-t[:,0]).mean()*1000),flush=True)
    assert not metadata
    reversals=[]
    for src,arm,qd,w,mode in sorted(seen):
        if mode=="quarter":
            series=[qps[(src,arm,qd,w,tag)] for tag in ORDERS]
            if np.any(np.diff(series)>1.e-7):
                reversals.append((src,arm,qd,w,(max(series)/series[0]-1)*100))
    print("Nonmonotone groups (diagnostic only):",reversals)
    (ideal,t0),(zero,t1)=sample["ideal"],sample["zero"]
    different=next(i for i,(a,b) in enumerate(zip(ideal,zero)) if a[2:]!=b[2:])
    print("copy20 example, first divergence",different,ideal[different],zero[different],
          "GPU idle us/batch, ideal and zero",t0,t1)
    print("All 540 policies and 90 complete quarter timelines matched. H016 ratio",
          qps["E011","single",20000,2,"quarter"]/qps["E011","single",20000,1,"quarter"])


if __name__=="__main__":
    main(sys.argv[1])

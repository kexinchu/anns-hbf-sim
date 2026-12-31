"""T036. Boundary sweep: only bulk/early W1...W3. No route or flow model imports."""
import csv
from collections import Counter
import json
import sys
import time
import numpy as np
from check_gpu import E, SP, npz, load_run, provenance, sha
from clock import Clock,schedule
from check_flow import phase_summary,expected,check_cells,close,rows

EDGE=E/"results/edge-001"
FLOW=E/"results/edge-flow-001"
GRID=json.loads((E/"configs/border.json").read_text())
SIZES=(16,20,22,24,26,32,40,44,48)


def groups(d):
    assert list(SIZES)==GRID["batch"] and GRID["window"]==[1,2,3]
    count=0
    for b in SIZES:
        for split in (0,1):
            each=[]
            for rep in (0,1):
                ix=np.flatnonzero((d["nominal"]==b)&(d["split"]==split)&(d["rep"]==rep))
                ix=ix[np.argsort(d["lo"][ix])]
                assert np.array_equal(d["lo"][ix],np.arange(0,1024,b))
                weight=d["b"][ix].astype(int)
                assert np.array_equal(weight,np.diff(np.r_[np.arange(0,1024,b),1024]))
                assert np.all(weight%2==0) and weight.sum()==1024
                assert d["hits"][ix].sum()==9735
                each.append(ix)
                count+=len(ix)
            yield b,split,np.stack(each)
    assert count==len(d["b"])


def gpu_check():
    provenance(EDGE)
    z,d,p=load_run(EDGE)
    assert len(z["data"])==4*sum((1024+k-1)//k for k in SIZES)
    assert d["peak"].max()<=7<<30 and d["n"].max()<=1<<20
    np.testing.assert_array_equal(z["fixed_buffers"],[2**32,512<<20,30000000*4,64<<20])
    assert np.array_equal(np.r_[0,d["n"].cumsum()],np.r_[d["offset"],len(p)])
    assert np.all((d["split"]==1)==(d["sq2"]>0))
    big=np.r_[0,d["b"].astype(int).cumsum()]
    assert len(z["answer"])==big[-1]==2048*len(SIZES)*2
    ref=npz(SP/"staged/p35.npz")
    truth=np.load("build/laion-ivf/scale/data/30m.gt.npy")[256:1280]
    toc=npz(SP/"directory.npz")
    lengths=toc["counts"]
    _,base,order=load_run()
    home=np.nonzero(base["b"]==1)[0]
    r=home[np.argsort(base["rep"][home]*1024+base["lo"][home])]
    # Each B1 trace was independently validated against the physical index.
    # Keep those 2,048 original sorted-page records in natural query order.
    single=[order[int(base["offset"][i]):int(base["offset"][i]+base["n"][i])] for i in r]
    scratch=np.zeros(7_500_000,dtype=np.int32)
    # A second, independent bitmap counts unique vector IDs per logical batch.
    postings=np.memmap(SP/"posting_ids.i32","<i4",mode="r")
    off=toc["record_offsets"]
    bit=np.zeros(30000000,bool)
    batches={}
    tail=0
    for b,split,ix in groups(d):
        for i in ix.ravel():
            lo,nq,rep=(int(d[k][i]) for k in ("lo","b","rep"))
            a=1024*rep+lo
            q=slice(a,a+nq)
            ui=slice(big[i],big[i+1])
            ans=z["answer"][ui]
            np.testing.assert_array_equal(ans,ref["answers"][q])
            assert d["hits"][i]==(ans[:,:,None]==truth[lo:lo+nq,None,:]).any(-1).sum()
            ranks=ref["selected_heads"][q]
            active=ref["active"][q]
            assert (lengths[ranks]*active).sum()==d["records"][i] and active.sum()==d["lists"][i]
            diff=sum(not np.array_equal(np.sort(x[m]),np.sort(y[k])) for x,m,y,k in
                     zip(ranks,active,z["live_heads"][ui],z["live_active"][ui]))
            assert diff==d["diff"][i]
            n,at,cut=(int(d[k][i]) for k in ("n","offset","first"))
            real=p[at:at+n]
            assert sum(len(single[j]) for j in range(a,a+nq))<=GRID["slot_limit"]
            if not split:
                assert np.all(np.diff(real)>0) and n==cut
                # Check both inclusions via one bounded scatter-gather.
                tag=int(i)+1
                scratch[real]=tag
                target=np.concatenate(single[a:a+nq])
                assert np.all(scratch[target]==tag)
                scratch[target]=-tag
                assert np.all(scratch[real]==-tag)
                scratch[np.concatenate(single[a:a+nq//2])]=tag
                belongs=scratch[real]==tag
                ordered=np.concatenate([real[belongs],real[~belongs]])
                hs=np.unique(ranks[active])
                refs=np.concatenate([postings[off[h]:off[h+1]] for h in hs])
                bit[refs]=True
                assert np.count_nonzero(bit)==d["distinct"][i]
                bit[refs]=False
                batches[b,rep,lo]=(ordered,int(belongs.sum()),d["distinct"][i])
            else:
                backup,k,unique=batches.pop((b,rep,lo))
                assert cut==k and unique==d["distinct"][i] and np.array_equal(real,backup)
            tail+=int(nq!=b)
        print("B",b,"split",split,"batches/pass",len(ix[0]),"last actual",int(d["b"][ix[0,-1]]),
              "max pages",int(d["n"][ix].max()),flush=True)
    assert not batches
    print("Edge",len(z["data"]),"batches including",tail,"short tails,",len(p),"page IDs,",big[-1],"frozen ordered results",flush=True)


def weighted_duration(lines,count):
    # Calculate the 99th percentile from a sorted weighted CDF instead of
    # expanding each batch into per-query copies.
    lat=lines[:,:,7]-lines[:,:,0]
    assert count.shape==lat.shape and np.all(count.sum(1)==1024)
    forward=np.argsort(lat.ravel())
    cdf=np.cumsum(count.ravel()[forward])
    v=lat.ravel()[forward]
    num=.99*(count.sum()-1)
    index=np.searchsorted(cdf,[int(num),int(num)+1],side="right")
    q99=v[index[0]]+(num-int(num))*(v[index[1]]-v[index[0]])
    return dict(mean0=np.dot(count[0],lat[0])/1024,mean1=np.dot(count[1],lat[1])/1024,
                mean_ms=(count*lat).sum()/2048,p99_ms=q99)


def run_flow():
    z,d,p=load_run(EDGE)
    sim=Clock(p,d)
    summary={}
    times={}
    stages={}
    for b,split,ix in groups(d):
        kind="early" if split else "bulk"
        stages[b,split]=phase_summary(ix,d)
        for w in (1,2,3):
            t=schedule(ix,sim,kind,w)
            key=f"{kind}_b{b}_w{w}"
            times[key]=t
            v=expected(d,z["fixed_buffers"],ix,w,b,kind,t)
            v.update(weighted_duration(t,d["b"][ix]))
            bad=[]
            if v["vram_gib"]>7:
                bad.append("memory")
            if v["mean_ms"]>10:
                bad.append("mean")
            v["status"]="+".join(bad) or "ok"
            summary[kind,b,w]=v
        print("replayed with explicit lengths",b,split,len(sim.cache),flush=True)
    print("Edge clock events",sim.submit,"with",len(sim.seen),"heap samples",sim.heap_pages,"pages",flush=True)
    await_archive(FLOW)
    meta=json.loads((FLOW/"run.json").read_text())
    raw=FLOW/"raw"
    versions={**meta["source_versions"]["sha256"],**meta["raw_sha256"],**json.loads((raw/"inputs.json").read_text())}
    for path,h in versions.items():
        assert sha(path)==h,path
    got=npz(raw/"timelines.npz")
    for row in rows(raw/"stages.csv"):
        check_cells(stages.pop((int(row["b"]),int(row["split"]))),row)
    assert not stages
    rows_ok=0
    seen=set()
    total=0
    for row in rows(raw/"policies.csv"):
        if row["kind"] not in ("bulk","early"):
            continue
        kind,b,w=row["kind"],int(row["b"]),int(row["w"])
        assert (kind,b,w) not in seen
        seen.add((kind,b,w))
        check_cells(summary[kind,b,w],row)
        label=f"{kind}_b{b}_w{w}"
        close(got[label],times[label])
        rows_ok+=1
        total+=times[label].size
    assert rows_ok==len(summary)==54
    print("Edge",len(versions),"hashes,",rows_ok,"main policies,",total,"timeline values.",
          Counter(y["status"] for y in summary.values()),flush=True)
    for method in ("serial","prefetch","early"):
        candidates=[(k,v) for k,v in summary.items() if v["method"]==method and v["status"]=="ok"]
        for req_both in (False,True):
            best=max(((k,v) for k,v in candidates if not req_both or max(v["mean0"],v["mean1"])<=10),key=lambda kv:kv[1]["qps"])
            k,v=best
            print(method,"require both",req_both,k,
                  {f:round(float(v[f]),6) for f in ("qps","mean_ms","p99_ms","mean0","mean1","vram_gib","exposed_ms")})
        if method=="prefetch":
            for key,item in summary.items():
                if key[0]=="bulk" and key[2]==2 and 8.5<item["mean_ms"]<11.5:
                    print("edge",key,item["status"],item["qps"],item["mean_ms"],item["mean0"],item["mean1"])


def await_archive(folder):
    for _ in range(180):
        try:
            state=json.loads((folder/"run.json").read_text())["status"]
            if state=="completed":
                return
            if state in ("failed","invalid"):
                raise ValueError((folder,state))
        except (FileNotFoundError,json.JSONDecodeError):
            pass
        time.sleep(5)
    raise TimeoutError(folder)


if __name__=="__main__":
    await_archive(EDGE)
    if sys.argv[1]=="--gpu-trace":
        gpu_check()
    elif sys.argv[1]=="--policies":
        run_flow()
    else:
        raise ValueError(sys.argv)

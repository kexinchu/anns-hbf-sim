"""T020. Independent E009 checks with a separate CPU reference for aligned payloads."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import sys

assert not sys.flags.optimize
here=Path(__file__).resolve().parent
exp=here.parent
base=Path("build/tier30/spann")
prior=exp.parent/"E008_gpu-single-copy"
src=dict(np.load(base/"staged/p35.npz"))
d=dict(np.load(base/"directory.npz"))
truth=np.load("build/laion-ivf/scale/data/30m.gt.npy")[256:1280]
query=np.load("build/laion-ivf/graph-v1/query.npy")[:1024]
saved=src["answers"].reshape(512,4,10)
members=np.memmap(base/"posting_ids.i32",mode="r",dtype="<i4")
heads=np.memmap(base/"index/SPTAGHeadVectors.bin",mode="r",offset=8,dtype="<f4").reshape(-1,512)
record=np.dtype([("id","<i4"),("values","<f2",512)])
aligned=dict(np.load(here/"reference.npz"))
single=json.loads((prior/"verification/reference-all.json").read_text())
tuple_pages=np.array(single["pages"])[:,1]
tuple_wait=np.array(single["wait_ms"])[:,1,:]
e8=dict(np.load(prior/"results/paired-001/raw/batches.npz"))
e8sort=np.argsort(e8["data"][:,0])
assert np.array_equal(e8["ids"][e8sort,1],saved)
assert np.array_equal(e8["page_sha256"][e8sort],single["page_sha256"])
order=np.arange(512)
assert np.array_equal(src["data"][:,0],order//256)
assert np.array_equal(src["data"][:,1],order%256*4)
assert np.array_equal(aligned["depths"],single["depths"])
cfg=json.loads((exp/"configs/paired.json").read_text())
assert cfg==dict(seed=90317,batch=4,inflight=1,probes=35,queries=1024,repeats=2,warmups=2,
                 block=6,vram_gib=7,depths=[512,4096,20000],min_retention=.9,rows=30_000_000)
assert np.array_equal(aligned["depths"],cfg["depths"])
assert aligned["sha256"]==hashlib.sha256((exp.parent/"E004_single-copy-layout/verification/independent.cpp").read_bytes()).hexdigest()
assert len(members)==82_527_928 and len(members)==d["record_offsets"][-1]
print("Audit NumPy",np.__version__,"aligned GiB",int(aligned["base"])/2**18,
      "tuple GiB",30_000_000/2**20,"ID table MiB",len(members)/2**18)


def verify(run,n):
    folder=exp/"results"/run
    meta=json.loads((folder/"run.json").read_text())
    assert meta["experiment_id"]=="E009" and meta["run_id"]==run
    assert meta["status"]=="completed" and meta["exit_code"]==0
    assert meta["source_versions"]["git"]=="c58dd196480cca6343c08d92487a59fa3953a584"
    for inventory in (meta["source_versions"]["sha256"],meta["dataset"]["sha256"],meta["raw_sha256"]):
        for path,digest in inventory.items():
            with Path(path).open("rb") as fd:
                assert hashlib.file_digest(fd,"sha256").hexdigest()==digest,path
        print(run,len(inventory),"hashes matched")
    img=meta["dataset"]["page_image"]
    stat=Path(img["path"]).stat()
    assert (stat.st_size,stat.st_mtime_ns)==(img["bytes"],img["mtime_ns"])
    ar=dict(np.load(folder/"raw/aligned.npz"))
    assert np.array_equal(np.diff(ar["offsets"]),np.ceil(d["counts"]/4))
    assert ar["offsets"][0]==0 and ar["offsets"][-1]==aligned["base"]
    assert np.array_equal(ar["pages"],aligned["pages"])
    assert np.array_equal(ar["depths"],aligned["depths"])
    np.testing.assert_allclose(ar["wait_ms"],aligned["wait"],rtol=0,atol=1e-10)
    b=dict(np.load(folder/"raw/batches.npz"))
    assert b["ids"].shape==(2*n,2,4,10)
    assert np.isfinite(b["data"]).all()
    obs=dict(zip(b["columns"],b["data"].T))
    rng=np.random.default_rng(90317)
    arm=rng.integers(0,2,n)
    sequence=[]
    for ids in np.array_split(rng.permutation(n),(n+5)//6):
        for rep in (0,1):
            for batch in rng.permutation(ids):
                sequence.append([int(batch+rep*256),int(arm[batch])^rep])
    np.testing.assert_array_equal(sequence,np.column_stack([obs["trace_index"],obs["single_first"]]))
    perm=obs["trace_index"].argsort()
    log={name:v[perm] for name,v in obs.items()}
    idx=np.r_[0:n,256:256+n]
    assert np.array_equal(log["trace_index"],idx)
    assert (log["single_first"][:n]+log["single_first"][n:]==1).all()
    for i,key in enumerate(["repeat","query_offset","hits","route_ms"]):
        assert np.array_equal(log[key],src["data"][idx,i])
    for key,col in [("old_pages",aligned["pages"]),("tuple_pages",tuple_pages),
                    ("old_wait_ms",aligned["wait"][:,-1]),("tuple_wait_ms",tuple_wait[:,-1])]:
        np.testing.assert_allclose(log[key],col[idx],rtol=0,atol=1e-10)
    assert np.array_equal(b["page_sha256"][perm],np.array(single["page_sha256"])[idx])
    assert log["peak_bytes"].max()<=7*2**30
    assert all(np.min(log[key])>0 for key in ("route_ms","issue_ms","indirect_ms","old_ms"))
    assert np.all((b["ids"]>=0)&(b["ids"]<30_000_000))
    assert np.all(np.diff(np.sort(b["ids"],axis=-1),axis=-1)>0)
    for j in (0,1):
        answer=b["ids"][perm,j]
        assert np.array_equal(answer,saved[idx])
        hits=[sum(len(set(out)&set(gt)) for out,gt in zip(batch,truth[(i%256)*4:(i%256)*4+4]))
              for batch,i in zip(answer,idx)]
        assert np.array_equal(hits,log["hits"])
    print(run,"ordered IDs and hits matched",len(idx),"batch pairs",sum(hits),"hits, peak GiB",
          log["peak_bytes"].max()/2**30)
    return log


def payload_audit():
    # CPU interpretation of stage_aligned's uint32 source indexes. Compare every byte
    # with independently parsed records, then recompute global top ten in FP64.
    total=0
    with (base/"posting.f16.img").open("rb") as img:
        for batch in (15,57,126,305,409,493):
            lane=(batch//3)%4
            i=batch*4+lane
            rank=src["selected_heads"][i]
            query_x=query[i%1024].astype(float)
            ids=[d["heads"][rank[:10]]]
            distances=[np.square(heads[rank[:10]].astype("<f2").astype(float)-query_x).sum(1)]
            for h in rank[src["active"][i]]:
                start,stop=d["record_offsets"][h:h+2]
                img.seek(int(d["offsets"][h])*4096)
                records=np.fromfile(img,dtype=record,count=stop-start)
                np.testing.assert_array_equal(records["id"],members[start:stop])
                k=np.arange(len(records)*256,dtype=np.int32)
                moved=records.view("<u4")[k+k//256+1].view("<f2").reshape(-1,512)
                assert np.array_equal(moved.view("<u2"),records["values"].view("<u2"))
                ids.append(members[start:stop])
                distances.append(np.square(moved.astype(float)-query_x).sum(1))
                total+=len(records)
            unique,first=np.unique(np.concatenate(ids),return_index=True)
            top=np.lexsort((unique,np.concatenate(distances)[first]))[:10]
            np.testing.assert_array_equal(unique[top],saved[batch,lane])
    print("Explicit alignment and FP64 checks",total,"rows, 6 ordered Top-10 queries")


def aggregate(x):
    t0=x["route_ms"]+x["old_ms"]
    t1=x["route_ms"]+x["issue_ms"]+x["indirect_ms"]
    cost=(t1-t0)*1000
    draws=np.random.default_rng(92020).integers(256,size=(5000,256))
    paper=np.random.default_rng(8008).choice(256,size=(5000,256))
    weights=np.stack([np.bincount(d,minlength=256) for d in paper])
    def exactboot(s):
        return weights @ (s[:256]+s[256:])/512
    def boot(t):
        return (t[:256]+t[256:])[draws].mean(axis=-1)/2
    def ci(t):
        return np.quantile(t,[.025,.975])
    print("cost us",cost.mean(),"95% interval",ci(boot(cost)),"by pass",cost.reshape(2,-1).mean(1))
    print("cost us by first arm, aligned first, single first",*[cost[x["single_first"]==j].mean() for j in (0,1)])
    print("mean pages/q",aligned["pages"].mean()/4,tuple_pages.mean()/4)
    report={int(r["qd"]):r for r in csv.DictReader((exp/"analysis/service.csv").open())}
    comp=list(csv.DictReader((exp/"analysis/components.csv").open()))
    assert set(report)==set(aligned["depths"]) and len(comp)==6
    for row in comp:
        stage=row["stage"]
        assert abs(float(row["mean_ms"])-x[stage].mean())<1e-8
        np.testing.assert_allclose(ci(exactboot(x[stage])),[float(row[k]) for k in ("lo","hi")],atol=1e-9,rtol=0)
        print(stage,x[stage].mean()*1000)
    for k,qd in enumerate(aligned["depths"]):
        rep=t0+aligned["wait"][:,k]
        one=t1+tuple_wait[:,k]
        dif=rep/.9-one
        budget=np.mean(dif)*1000+cost.mean()
        metrics=dict(recall=x["hits"].sum()/20480,replica_qps=len(rep)*4000/rep.sum(),
                     tuple_qps=len(one)*4000/one.sum(),retained=rep.sum()/one.sum(),
                     replica_p99=np.quantile(rep,.99),tuple_p99=np.quantile(one,.99),
                     replica_ms=rep.mean(),tuple_ms=one.mean(),budget_us=budget,cost_us=cost.mean(),
                     first_pass=rep[:256].sum()/one[:256].sum(),second_pass=rep[256:].sum()/one[256:].sum(),
                     slower=int(np.sum(one[:256]+one[256:]>rep[:256]+rep[256:])))
        assert all(abs(float(report[qd][k])-v)<1e-8 for k,v in metrics.items())
        np.testing.assert_allclose(ci(exactboot(rep)/exactboot(one)),
                                   [float(report[qd][k]) for k in ("lo","hi")],atol=1e-9,rtol=0)
        print("QD",qd,"matched",metrics)
        print("wait ms",aligned["wait"][:,k].mean(),tuple_wait[:,k].mean(),
              "headroom us",dif.mean()*1e3,"CI",ci(boot(rep)/boot(one)))
        print("retention by aligned first, single first",
              *[rep[x["single_first"]==j].mean()/one[x["single_first"]==j].mean() for j in (0,1)])
        def tail(v):
            return np.quantile(v.reshape(2,-1)[:,draws],.99,axis=(0,2))
        print("P99 increment CI ms",ci(tail(one)-tail(rep)))
        # Expose whether the shared service denominator changes threshold conclusions.
        print("retention without shared route", (rep-x["route_ms"]).mean()/(one-x["route_ms"]).mean(),
              "minimal common route us for 90%",1000*(x["route_ms"].mean()-9*dif.mean()))


verify("smoke-001",8)
data=verify("paired-001",256)
payload_audit()
aggregate(data)

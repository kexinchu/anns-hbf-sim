"""Aggregate paired B4 observations, with independently switchable landing paths."""
from pathlib import Path
import csv
import numpy as np

exp=Path(__file__).resolve().parents[1]
import sys
run=sys.argv[1] if len(sys.argv)>1 else "paired-001"
if run not in ("paired-001","confirm-001"):
    raise SystemExit("Pass paired-001 or confirm-001")
out=exp/"analysis" if run=="paired-001" else exp/"analysis"/run
out.mkdir(exist_ok=True)
raw=np.load(exp/"results"/run/"raw/batches.npz")
arms=raw["arms"]
A=len(arms)
indices=np.lexsort((raw["data"][:,0],raw["data"][:,3]))
def reshape(x):
    return x[indices].reshape((A,512)+x.shape[1:])
d={k:reshape(x) for k,x in zip(raw["columns"],raw["data"].T)}
assert (d["arm"]==np.arange(A)[:,None]).all()
assert (d["trace_index"]==np.arange(512)).all()
assert (d["order"][:,:256]+d["order"][:,256:]==A-1).all()
assert (np.sort(d["order"],axis=0)==np.arange(A)[:,None]).all()
assert (d["peak_bytes"]<=7*2**30).all()
tr=np.load("build/tier30/spann/staged/p35.npz")
truth=np.load("build/laion-ivf/scale/data/30m.gt.npy")[256:1280]
ids=reshape(raw["ids"])
assert (ids==tr["answers"].reshape(512,4,10)).all()
hit=(ids.reshape(A,2,1024,10,1)==truth[None,None,:,None,:]).any(-1).reshape(A,512,40).sum(2)
assert (hit==d["hits"]).all() and (d["route_ms"]==tr["data"][:,3]).all()
assert (d["distinct_ids"]==d["distinct_ids"][0]).all()
media=reshape(raw["media_ms"])
hashes=reshape(raw["hashes"])
prior=np.load("experiments/E010_partial-layout/results/partial-001/raw/replay.npz")
for i,arm in enumerate(arms):
    name={"full":"replica","single":"tuple","mask0":"tuple"}.get(arm,"singleton"+arm[4:])
    j=list(prior["names"]).index(name)
    assert (hashes[i,:,0]==prior["page_sha256"][:,j]).all()
    assert raw["capacity_pages"][i]*4096==prior["payload_bytes"][j]
    assert np.array_equal(d["pages"][i],prior["pages"][:,j])
    if not arm.startswith("mask"):
        np.testing.assert_allclose(media[i,:,0],prior["wait_ms"][:,j,:],atol=1e-10,rtol=0)
assert (media[:,:,1]+1e-10>=media[:,:,0]).all()
wire=d["chunks"]*1024 if "chunks" in d else d["pages"]*4096
if "mask0" in arms:
    assert (wire[2]==d["distinct_ids"][2]*1024).all()
assert (wire>=d["distinct_ids"]*1024).all() and (wire<=d["pages"]*4096).all()
def write(name,rows):
    with (out/name).open("w") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
def bw(b,t):
    return b.sum()/t.sum()/1e6
weights=np.random.default_rng(11011).multinomial(256,[1/256]*256,size=5000)
def boot(v):
    return weights@v.reshape(2,256).mean(0)/256
def ci(x):
    return np.percentile(x,[2.5,97.5])
control=d["sq_ms"]+d["cq_ms"]
pre=d["route_ms"]+d["map_ms"]+d["sq_ms"]
post=d["cq_ms"]+d["score_ms"]
sink=np.median(np.stack([d[f"write{j}_ms"] for j in range(3)]),axis=0)
summary=[]
cost=[]
for i,arm in enumerate(arms):
    cost.append(dict(arm=arm,commands=d["commands"][i].mean(),peak_gib=d["peak_bytes"][i].max()/2**30,
        median_write_gbs=bw(wire[i],sink[i]),write_ms=sink[i].mean(),**{k:d[k][i].mean()
        for k in ["route_ms","map_ms","sq_ms","cq_ms","score_ms","copy_ms"]}))
for mode in ("direct","no_landing","bounce"):
    for k,qd in enumerate(raw["depths"]):
        baseline=media[:,:,0,k]
        wait=media[:,:,int(mode!="no_landing"),k]
        copy=d["copy_ms"] if mode=="bounce" else 0.
        total=pre+post+wait+copy
        extra=control+wait-baseline+copy
        full=total[0]
        for i,arm in enumerate(arms):
            t=total[i]
            bybatch=t.reshape(2,256).mean(0)
            retention=full.mean()/t.mean()
            low,high=ci(boot(full)/boot(t))
            slo,shi=ci(boot(total[1])/boot(t))
            incr=extra[i]-extra[0]/.9
            budget=full/.9-t
            lo,hi=ci(boot(incr)*1e3)
            row=dict(mode=mode,qd=qd,arm=arm,capacity_gib=raw["capacity_pages"][i]/262144,
                recall=hit[i].mean()/40,pages_q=d["pages"][i].mean()/4,return_mb_q=wire[i].mean()/4e6,
                media_ms=baseline[i].mean(),receive_ms=wait[i].mean(),extra_ms=extra[i].mean(),
                mean_ms=t.mean(),p99_ms=np.percentile(t,99),qps=4000/t.mean(),retention=retention,
                retention_lo=low,retention_hi=high,speed_vs_single=total[1].mean()/t.mean(),speed_lo=slo,speed_hi=shi,
                busy_gbs=bw(wire[i],wait[i]),e2e_gbs=bw(wire[i],t),
                useful_gbs=bw(d["distinct_ids"][i]*1024,t),budget_charge_us=incr.mean()*1000,
                charge_lo=lo,charge_hi=hi,new_margin_us=budget.mean()*1000,
                slower_batches=int(np.sum(bybatch>full.reshape(2,256).mean(0))),
                qps0=4000/t[:256].mean(),qps1=4000/t[256:].mean())
            summary.append(row)
            if mode=="direct":
                print(qd,arm,*[round(row[c],3) for c in ("qps","p99_ms","retention","busy_gbs","e2e_gbs","budget_charge_us","new_margin_us")])
write("service.csv",summary)
write("components.csv",cost)
np.savez_compressed(out/"stages.npz",arms=arms,depths=raw["depths"],pre=pre,post=post,
                    media=media,wire=wire,useful=d["distinct_ids"]*1024,write=sink,score=d["score_ms"],
                    route=d["route_ms"],pages=d["pages"],peak=d["peak_bytes"].max())
print("All ordered IDs, recalls, addresses, capacities and unmasked HBF clocks match E010.",hit.mean()/40)

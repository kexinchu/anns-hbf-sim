"""Paired service model on the original selected batches, grouped bootstrap."""
import csv
from pathlib import Path
import numpy as np

exp=Path(__file__).resolve().parents[1]
raw=np.load(exp/"results/paired-001/raw/batches.npz")
perm=np.argsort(raw["data"][:,0])
r={k:x[perm] for k,x in zip(raw["columns"],raw["data"].T)}
assert (r["trace_index"]==np.arange(512)).all()
assert (r["single_first"][:256]+r["single_first"][256:]==1).all()
assert r["peak_bytes"].max()<7<<30
trace=np.load("build/tier30/spann/staged/p35.npz")
layout=np.load("experiments/E004_single-copy-layout/results/layout-001/raw/layout.npz")
aligned=np.load(exp/"results/paired-001/raw/aligned.npz")
assert np.array_equal(layout["depths"],aligned["depths"])
pages,waits=layout["pages"],layout["wait_ms"]
pages[:,0]=aligned["pages"]
waits[:,0,:]=aligned["wait_ms"]
print("Aligned GiB",aligned["offsets"][-1]*4096/2**30,"pages/query",pages[:,0].mean()/4)
ids=raw["ids"][perm]
assert np.array_equal(ids[:,0],ids[:,1]) and np.array_equal(ids[:,0].reshape(-1,10),trace["answers"])
gt=np.load("build/laion-ivf/scale/data/30m.gt.npy")[256:1280]
hits=(ids[:,0].reshape(2,1024,10,1)==gt[None,:,None,:]).any(-1).reshape(512,40).sum(1)
assert (hits==r["hits"]).all()
assert (r["route_ms"]==trace["data"][:,3]).all()
for i,name in [(0,"old"),(3,"tuple")]:
    assert np.array_equal(r[name+"_wait_ms"],waits[:,i,-1])
    assert np.array_equal(r[name+"_pages"],pages[:,i])
draws=np.random.default_rng(8008).integers(0,256,(5000,256))
def boot(x):
    return x.reshape(2,256).mean(0)[draws].mean(1)
def ci(v):
    return np.percentile(v,[2.5,97.5])
def write(name,rows):
    with (exp/"analysis"/name).open("w") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
out=[]
delta=r["issue_ms"]+r["indirect_ms"]-r["old_ms"]
print("Recall, peak GiB",hits.mean()/40,r["peak_bytes"].max()/2**30)
print("Issue / baseline score / indirect / net usec",*[v.mean()*1000 for v in (r["issue_ms"],r["old_ms"],r["indirect_ms"],delta)],ci(boot(delta)*1000))
print("Cost delta by single-first",*[delta[r["single_first"]==i].mean()*1e3 for i in (0,1)])
for k,depth in enumerate(layout["depths"]):
    old=r["route_ms"]+r["old_ms"]+waits[:,0,k]
    new=r["route_ms"]+r["issue_ms"]+r["indirect_ms"]+waits[:,3,k]
    lo,hi=ci(boot(old)/boot(new))
    budget=(old/.9-old+waits[:,0,k]-waits[:,3,k]).mean()*1000
    row=dict(qd=depth,recall=hits.mean()/40,replica_qps=4000/old.mean(),tuple_qps=4000/new.mean(),
             retained=old.mean()/new.mean(),lo=lo,hi=hi,replica_p99=np.percentile(old,99),
             tuple_p99=np.percentile(new,99),replica_ms=old.mean(),tuple_ms=new.mean(),
             budget_us=budget,cost_us=delta.mean()*1000,first_pass=old[:256].mean()/new[:256].mean(),
             second_pass=old[256:].mean()/new[256:].mean(),slower=int((new.reshape(2,-1).mean(0)>old.reshape(2,-1).mean(0)).sum()))
    out.append(row)
    print(row)
write("service.csv",out)
write("components.csv",[dict(stage=k,mean_ms=r[k].mean(),lo=ci(boot(r[k]))[0],hi=ci(boot(r[k]))[1])
    for k in ("route_ms","old_ms","issue_ms","indirect_ms","old_wait_ms","tuple_wait_ms")])

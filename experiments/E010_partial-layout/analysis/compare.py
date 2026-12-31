"""Batch-paired savings and conditional throughput with archived E009 compute times."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

EXP=Path("experiments/E010_partial-layout")
run_id=sys.argv[1]
cfg=json.loads((EXP/"configs/partial.json").read_text())
base=EXP/"results"/run_id/"raw"
sys.path.insert(0,str(EXP/"code"))
from pages import load

with np.load(base/"replay.npz") as f:
    r=dict(f)
names=list(r["names"])
assert names[:2]==["replica","tuple"]
counts=r["pages"]
wait=r["wait_ms"]
hits=r["hits"]
assert np.array_equal(r["trace_index"],np.arange(512))
assert hits.sum()==19470
draws=np.random.default_rng(cfg["seed"]).integers(0,256,size=(cfg["bootstrap"],256))


def paired(x):
    return x.reshape(2,256).mean(0)


def boot(x):
    return paired(x)[draws].mean(1)


def interval(x):
    return np.percentile(x,[2.5,97.5])


def write(suffix,rows):
    with (EXP/"analysis"/f"{run_id}-{suffix}.csv").open("w") as f:
        out=csv.DictWriter(f,fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)


# Appended pages: exact ID ranges distinguish the secondary region from base vectors.
appended=np.zeros_like(counts)
with (base/"addresses.z").open("rb") as stream:
    for j in range(2,len(names)):
        for i in range(len(counts)):
            source=r["replay_source"][i,j]
            if source==i:
                addresses=load(stream,r["address_spans"][i,j])
                appended[i,j]=len(addresses)-np.searchsorted(addresses,cfg["base_vectors"]//4)
            else:
                appended[i,j]=appended[source,j]
        assert np.all(counts[:,1]-counts[:,j]<=3*appended[:,j])
for p in cfg["pct"]:
    assert np.array_equal(appended[:,names.index(f"singleton{p}")],appended[:,names.index(f"prefix{p}")])

route,old,issue,indirect=r["control_ms"].T
service=[]
rows=[]
for j,name in enumerate(names):
    q=counts[:,j]/4
    saved=1-q.mean()*4/counts[:,1].mean()
    lo,hi=interval(1-boot(counts[:,j])/boot(counts[:,1]))
    added=appended[:,j].mean()/4
    avoided=(counts[:,1].mean()-counts[:,j].mean())/4
    rows.append(dict(name=name,payload_gib=r["payload_bytes"][j]/2**30,recall=hits.mean()/40,pages_q=q.mean(),
                    saved_fraction=saved,lo=lo,hi=hi,worse_batch_ids=int((paired(counts[:,j]-counts[:,1])>0).sum()),
                    added_pages_q=added,avoided_base_pages_q=(avoided+added if added else ""),
                    net_saved_q=avoided,saved_per_added_page=avoided/added if added else "",
                    excess_gap_closed=avoided*4/(counts[:,1]-counts[:,0]).mean()))
    print(name,"pages/q",round(q.mean(),2),"saved %",round(saved*100,3),"95% interval",np.round([lo*100,hi*100],3),
          "net/page",round(avoided/added,3) if added else "-")
    for k,qd in enumerate(r["depths"]):
        stalled=wait[:,j,k]
        saved_us=(wait[:,1,k]-stalled)*1000
        low,high=interval(boot(saved_us))
        full=route+old+wait[:,0,k]
        duration=route+(old if j==0 else issue+indirect)+stalled
        service.append(dict(name=name,qd=qd,wait_us=stalled.mean()*1e3,p99_wait_us=np.percentile(stalled,99)*1e3,
                         saved_us=saved_us.mean(),saved_lo=low,saved_hi=high,
                         slower_batch_ids=int((paired(saved_us)<0).sum()),
                         conditional_ms=duration.mean(),conditional_p99_ms=np.percentile(duration,99),
                         conditional_qps=4000/duration.mean(),conditional_retained=full.mean()/duration.mean(),
                         budget_for_90pct_us=(full.mean()/.9-duration.mean())*1000,
                         budget_for_parity_us=(full.mean()-duration.mean())*1000))
write("pages",rows)
write("service",service)
extra=[]
for p in cfg["pct"]:
    opt=names.index("singleton"+str(p))
    for ref in ("tuple","prefix"+str(p),"dense"+str(p)):
        j=names.index(ref)
        d=(counts[:,j]-counts[:,opt])/4
        low,high=interval(boot(d))
        extra.append(dict(pct=p,reference=ref,mean_saved_pages_q=d.mean(),lo=low,hi=high,
                          fraction_saved=1-counts[:,opt].sum()/counts[:,j].sum(),
                          fewer=int((paired(d)>0).sum()),equal=int((paired(d)==0).sum()),more=int((paired(d)<0).sum())))
write("paired",extra)
target=str(cfg["primary_pct"])
opt=names.index("singleton"+target)
print("H011",rows[opt]["saved_fraction"]>=cfg["primary_min_saved"] and all(
    counts[:,opt].mean()<counts[:,names.index(name+target)].mean() for name in ["prefix","dense"]))

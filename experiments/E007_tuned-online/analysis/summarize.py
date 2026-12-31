"""Recompute per-query recall and paired timing effects without pooling dependent repeats."""
import csv
from pathlib import Path
import sys
import numpy as np

EXP=Path("experiments/E007_tuned-online")
ROOT=Path("build/tier30/spann")
sys.path.insert(0,"experiments/E002_adaptive-postings/code")
from online import Policy

def write(name,rows):
    with (EXP/"analysis"/name).open("w") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

raw=np.load(EXP/"results/tuned-001/raw/batches.npz")
d=dict(zip(raw["columns"],raw["data"].T))
order=np.lexsort((d["query_offset"],d["repeat"],d["arm"]))
arms=raw["arms"]
assert len(order)==len(arms)*512
data={k:x[order].reshape(len(arms),2,256) for k,x in d.items()}
assert (data["repeat"]==np.arange(2)[None,:,None]).all()
assert (data["query_offset"]==np.arange(0,1024,4)).all()
assert (data["peak_bytes"]<=7<<30).all()
idx=np.load(ROOT/"directory.npz")
policy=Policy(idx["counts"],idx["offsets"])
lens=np.diff(idx["offsets"])
members=np.load(ROOT/"validation/gt_final.npz")
truth=np.load("build/laion-ivf/scale/data/30m.gt.npy")[256:1280]
pos=np.searchsorted(members["ids"],truth)
assert (members["ids"][pos]==truth).all()
resident=members["ids_that_are_heads"][pos]
owners=members["heads"][pos]
ids=raw["ids"][order].reshape(len(arms),2,1024,10)
ranks=raw["heads"][order].reshape(len(arms),2,1024,64)
active=raw["active"][order].reshape(ranks.shape)
scores=raw["distances"][order].reshape(ranks.shape)
assert (ranks[0:3]==ranks[0]).all()
assert (scores[0:3]==scores[0]).all()
assert (data["route_ms"][:3]==data["route_ms"][0]).all()
assert np.all(np.diff(np.sort(ids,axis=-1),axis=-1)>0)
hits=(ids[:,:,:,:,None]==truth[None,None,:,None,:]).any(3)
assert np.array_equal(hits.reshape(len(arms),2,256,40).sum(-1),data["hits"])
mismatches=[]
for i,arm in enumerate(arms):
    for j in range(2):
        rank=ranks[i,j]
        score=scores[i,j]
        if arm=="adaptive":
            expected=policy(rank,score)
        else:
            cap=score[:,:1]*np.float32({40:1.418,44:1.405}[int(arm[-2:])])
            expected=((np.maximum.accumulate(score,axis=1)<=cap)|(cap.astype("f8")<=.1)) & (idx["counts"][rank]>0)
            expected[:,int(arm[-2:]):]=False
        assert np.array_equal(expected,active[i,j])
        probes=np.where(expected,rank,-2)
        covered=(owners[:,:,:,None]==probes[:,None,None,:]).any((2,3)) & ~resident
        covered |= (truth[:,:,None]==idx["heads"][rank[:,:10]][:,None,:]).any(-1)
        mismatches.append(int((covered!=hits[i,j]).sum()))
        assert (covered|~hits[i,j]).all()
        for b,requests in enumerate(probes.reshape(256,-1)):
            unique=np.unique(requests[requests>=0])
            assert lens[unique].sum()==data["pages"][i,j,b]
print("Coverage / output mismatches",mismatches)
service=data["route_ms"]+data["publish_ms"]+data["hbf_ms"]+data["score_ms"]
rng=np.random.default_rng(5005)
draws=rng.integers(0,256,(5000,256))
def bootstrap(x):
    return x.mean(0)[draws].mean(1)
def bounds(values):
    return np.percentile(values,[2.5,97.5])
summary=[]
pairs=[]
for i,arm in enumerate(arms):
    rec=hits[i].mean()
    lo,hi=bounds(bootstrap(data["hits"][i]/40))
    time=service[i]
    row=dict(path=arm,recall=rec,recall_lo=lo,recall_hi=hi,qps=4000/time.mean(),mean_ms=time.mean(),
        p99_ms=np.percentile(time,99),pages_q=data["pages"][i].mean()/4,lists_q=data["lists"][i].mean()/4,
        records_q=data["records"][i].mean()/4,peak_gib=data["peak_bytes"][i].max()/2**30,
        refill_lists=int(data["extra_reads"][i].sum()))
    for field in ("route_ms","selection_ms","publish_ms","hbf_ms","score_ms"):
        row[field]=data[field][i].mean()
    for j in range(2):
        row[f"qps{j}"]=4000/time[j].mean()
        row[f"recall{j}"]=hits[i,j].mean()
    summary.append(row)
    if arm!="adaptive":
        s=bootstrap(time)/bootstrap(service[2])
        saved=1-bootstrap(data["pages"][2])/bootstrap(data["pages"][i])
        dif=bootstrap((data["hits"][2]-data["hits"][i])/40)
        pairs.append(dict(base=arm,throughput_ratio=time.mean()/service[2].mean(),
            ratio_lo=bounds(s)[0],ratio_hi=bounds(s)[1],page_saving=1-data["pages"][2].mean()/data["pages"][i].mean(),
            saving_lo=bounds(saved)[0],saving_hi=bounds(saved)[1],recall_diff_lo=bounds(dif)[0],
            recall_diff_hi=bounds(dif)[1],batches_slower=int((service[2].mean(0)>time.mean(0)).sum())))
    print(arm,round(rec,6),round(row["qps"],2),round(row["pages_q"],2),round(row["p99_ms"],4))
write("performance.csv",summary)
write("effects.csv",pairs)

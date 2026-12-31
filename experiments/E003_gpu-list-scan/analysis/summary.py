from pathlib import Path
import csv
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
FILE=ROOT/"results/paired-001/raw/batches.npz"
trace=np.load(FILE)
data=dict(zip(trace["columns"],trace["data"].T))
truth=np.load("build/laion-ivf/scale/data/30m.gt.npy")[256:1280]
assert np.array_equal(trace["ids"][:,0],trace["ids"][:,1])
assert np.max(data["peak_bytes"])<=7*2**30
index=data["query_offset"].astype(int)[:,None]+np.arange(4)
matched=(trace["ids"][:,0,:,:,None]==truth[index][:,:,None,:]).any(2)
np.testing.assert_array_equal(matched.sum((1,2)),data["hits"])
order=np.lexsort([data["query_offset"],data["repeat"]])
np.testing.assert_array_equal(index[order].reshape(2,-1),np.tile(np.arange(1024),(2,1)))
for name in ["pub_first","scan_first"]:
    assert np.all(data[name][order].reshape(2,256).sum(0)==1)
rng=np.random.default_rng(303)
draws=rng.integers(256,size=(5000,256))
def resample_ms(series):
    return series[order].reshape(2,-1).mean(0)[draws].mean(1)
rows=[]
for pub,scan in (("gpu","old"),("gpu","warp"),("host","old"),("host","warp")):
    time=data["graph_ms"]+data[pub+"_pub_ms"]+data["hbf_ms"]+data[scan+"_ms"]
    if not rows:
        base=time
    ratio=resample_ms(base)/resample_ms(time)
    stats=dict(path=pub+"-"+scan,recall=matched.mean(),qps=4000/time.mean(),
        mean_ms=time.mean(),p99_ms=np.percentile(time,99),speedup=base.mean()/time.mean(),
        low=np.percentile(ratio,2.5),high=np.percentile(ratio,97.5),
        graph_ms=data["graph_ms"].mean(),publish_ms=data[pub+"_pub_ms"].mean(),
        hbf_ms=data["hbf_ms"].mean(),score_ms=data[scan+"_ms"].mean(),
        pages_q=data['pages'].mean()/4,peak_gib=data['peak_bytes'].max()/2**30)
    for rep in (0,1):
        part=data["repeat"]==rep
        stats[f"qps_{rep}"]=4000/time[part].mean()
        stats[f"recall_{rep}"]=data["hits"][part].mean()/40
    rows.append(stats)
    print(" ".join(f"{k}={v if k=='path' else round(float(v),5)}" for k,v in stats.items()))
print("Extra lists loaded:",data["missing"].sum())
with (ROOT/"analysis/paired.csv").open("w") as f:
    w=csv.DictWriter(f,fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)

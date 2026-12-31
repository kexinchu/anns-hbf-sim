"""Combine independent, shuffled GPU SPANN retrieval runs without rounding the throughput."""
import csv
from pathlib import Path
import numpy as np

root=Path("build/tier-frontier/spann/graph-head")
trials=[root/"trial1",root/"trial2"]
meta=[{r["setting"]:r for r in csv.DictReader((p/"metrics.csv").open())} for p in trials]
assert meta[0].keys()==meta[1].keys()
truth=np.load("build/laion-ivf/graph-v1/truth.npy")[:1024]
rows=[]
for setting,first in meta[0].items():
    p=int(setting.split("=")[1])
    x=[np.load(t/f"p{p}.npz") for t in trials]
    hits=[]
    for v in x:
        ans=v["answers"]
        assert ans.shape==truth.shape and not np.any(np.diff(np.sort(ans,axis=1))==0)
        score=(ans[:,:,None]==truth[:,None,:]).any(1).sum(1)
        np.testing.assert_array_equal(score,v["hits"])
        hits.append(score.mean()/10)
    pages_q=np.mean([v["pages"].sum()/len(truth) for v in x])
    lists_q=np.mean([(v["req_pages"]>0).sum()/len(truth) for v in x])
    times=np.stack([v["gpu_wall_ms"].squeeze(axis=1) for v in x])
    waits=np.stack([v["wait_ms"] for v in x])
    service=times.sum(2)+waits
    total=service.mean()
    rate=4000/total
    rows.append(dict(first,recall=np.mean(hits),min_run_recall=min(hits),max_run_recall=max(hits),
                     pages_q=pages_q,lists_q=lists_q,qps=rate,mean_ms=total,p99_ms=np.percentile(service,99),wait_ms=waits.mean(),
                     gpu_ms=times.sum(2).mean(),route_ms=times[:,:,0].mean(),
                     traffic_gbs=pages_q*4096*rate/1e9,
                     min_run_qps=min(4000/service.mean(1)),max_run_qps=max(4000/service.mean(1))))
with (root/"paired.csv").open("w") as out:
    w=csv.DictWriter(out,fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)

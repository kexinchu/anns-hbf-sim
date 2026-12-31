import csv
from pathlib import Path
import numpy as np

exp=Path("experiments/E004_single-copy-layout")
trace=np.load(exp/"results/layout-001/raw/layout.npz")
output=[]
for k,depth in enumerate(trace["depths"]):
    service=trace["gpu_ms"][:,None]+trace["wait_ms"][:,:,k]
    for j,name in enumerate(trace["names"]):
        t=service[:,j]
        output.append(dict(qd=depth,layout=name,
           recall=trace["hits"].mean()/40,physical_gib=trace["payload_bytes"][j]/2**30,
           extra_index_mib=0 if j==0 else trace["extra_bytes"]/2**20,
           largest_batch_mib=trace["pages"][:,j].max()/256,pages_q=trace["pages"][:,j].mean()/4,
           wait_ms=trace["wait_ms"][:,j,k].mean(),conditional_qps=4000/t.mean(),mean_ms=t.mean(),
           p99_ms=np.percentile(t,99),retained=service[:,0].mean()/t.mean(),
           budget_us=(service[:,0].mean()/.9-t.mean())*1000))
with (exp/"analysis/layout.csv").open("w") as f:
    w=csv.DictWriter(f,fieldnames=output[0])
    w.writeheader()
    w.writerows(output)

"""Uncalibrated bank/transfer queue sensitivity; not measured HBF or a bound.
Hypothetical page-key modulo bank mapping; serialized sense per bank; whole-query
sense-before-transfer barrier (no overlap); shared aggregate transfer; two workers.
Retains measured non-IO phases, omits IO unpack and HBF protocol/control overhead.
No physical layout, GPU contention, thermal or power calibration. 4KiB model pages.
Parameters are scenario assumptions, not inferred device specifications.
"""
from pathlib import Path
import numpy as np,csv,heapq
root=Path(__file__).resolve().parent;out=root/'analysis';rows=[]
for budget in (50000,100000):
 a=np.load(root/'evidence'/f'native-fused-{budget//1000}k-full-phase-profile.npz');p=a['phases'];hits=a['hits']
 b=np.load(root/'evidence'/f'candidate-bank-sensitivity-{budget}.npz');hist=b['striped_1024_counts'];page_counts=b['page_counts']
 assert np.array_equal(b['page_counts'],hist.sum(1)) and np.array_equal(b['page_counts'],p[:,5])
 for banks in (64,256,1024):
  counts=hist.reshape(10000,1024//banks,banks).sum(1)
  for bw in (64,384):
   for sense in (5,20):
    for rate in (1,2,4,8,16,32,64):
     for seed in (41231,41232,41233):
      rng=np.random.default_rng(seed)
      def replay(duration,minimum):
       due=0.;times=[]
       while due<duration or len(times)<minimum:
        due+=rng.exponential(1/rate);times.append(due)
       ids=rng.permutation(np.arange(2000,10000));workers=[0.,0.];bank_free=np.zeros(banks);transfer=0.;lat=[];finish=0.
       for j,arrival in enumerate(times):
        i=ids[j%len(ids)];start=max(arrival,heapq.heappop(workers));ready=start+p[i,0]+p[i,1]
        active=counts[i]>0;bank_free[active]=np.maximum(ready,bank_free[active])+counts[i,active]*sense*1e-6
        transfer=max(bank_free[active].max(),transfer)+page_counts[i]*4096/(bw*1e9)
        done=transfer+p[i,3]+p[i,4];heapq.heappush(workers,done);lat.append(done-arrival);finish=max(finish,done)
       return len(times)/finish,float(np.quantile(lat,.99,method='inverted_cdf'))
      replay(60,1);qps,p99=replay(120,1000)
      rows.append(dict(kind='UNCALIBRATED_BANK_MODEL',budget=budget,banks=banks,bandwidth_GBs=bw,sense_us=sense,arrival_qps=rate,seed=seed,qps=qps,p99_s=p99,full_recall=float(hits.mean()/10),slo_pass=p99<=.1))
with (out/'fused-bank-model-sensitivity.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
(out/'fused-bank-model-assumptions.txt').write_text(__doc__)
print('saved',len(rows),'uncalibrated scenarios')

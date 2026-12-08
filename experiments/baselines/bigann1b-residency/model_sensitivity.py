"""UNCALIBRATED storage-substitution sensitivity, NOT measured HBF performance.
Assume two FCFS workers, shared serialized byte-transfer resource; trace CPU/GPU
phases retained except IO+unpack (removed optimistically); no bank conflicts,
thermal effects, command costs, GPU contention, or physical HBF validation.
Does not establish a throughput upper bound for arbitrary implementations.
"""
import numpy as np,json,csv,heapq
from pathlib import Path
root=Path(__file__).resolve().parent;out=root/'analysis';out.mkdir(exist_ok=True)
rows=[]
for budget in (50000,100000):
 trace=np.load(root/'evidence'/f'native-{budget//1000}k-full-phase-profile.npz');p=trace['phases'];hits=trace['hits']
 assert p.shape==(10000,8) and hits.mean()/10>=.95
 for bandwidth in (20,64,128,384):
  for latency_us in (5,20):
   for rate in (1,2,4,8,16,32,64):
    for seed in (41231,41232,41233):
     rng=np.random.default_rng(seed)
     def replay(duration,minimum):
      due=0.;times=[]
      while due<duration or len(times)<minimum:
       due+=rng.exponential(1/rate);times.append(due)
      ids=rng.permutation(np.arange(2000,10000));workers=[0.,0.];transfer_free=0.;lat=[];qs=[];finish=0.
      for j,arrival in enumerate(times):
       i=ids[j%len(ids)];start=max(arrival,heapq.heappop(workers))
       ready=start+p[i,0]+p[i,1]+latency_us*1e-6
       transfer_free=max(ready,transfer_free)+p[i,7]/(bandwidth*1e9)
       done=transfer_free+p[i,3]+p[i,4]
       heapq.heappush(workers,done);lat.append(done-arrival);qs.append(hits[i]);finish=max(finish,done)
      return len(times)/finish,float(np.quantile(lat,.99,method='inverted_cdf')),float(np.mean(qs)/10)
     replay(60,1);qps,p99,recall=replay(120,1000)
     rows.append(dict(kind='UNCALIBRATED_MODEL',budget=budget,bandwidth_GBs=bandwidth,latency_us=latency_us,arrival_qps=rate,seed=seed,qps=qps,p99_s=p99,sample_recall=recall,full_recall=float(hits.mean()/10),slo_pass=p99<=.1))
with (out/'storage-substitution-sensitivity.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
(root/'analysis'/'model-assumptions.txt').write_text(__doc__)
print('saved',len(rows),'explicitly uncalibrated sensitivity points')

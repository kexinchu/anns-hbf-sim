"""Run on remote server only. Models are explicitly not measured HBF latencies."""
import json,subprocess,csv
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent
cfg=json.loads((p/'selected.json').read_text());L=cfg['L']
with open(p/'bang_parents.bin','rb') as f:
    rows,B=np.fromfile(f,np.uint32,2);a=np.fromfile(f,np.uint32).reshape(int(rows),int(B))
assert B==4096
stage=4096*(L+50)*2308
budget=8*1024**3
capacity=(budget-stage)//2316 # full node plus 8-byte lookup metadata; PQ separately resident
assert capacity>0
subprocess.run([str(p/'cache_bfs'),str(p/'laion'),str(capacity),str(p/'modeled_cache.bin')],check=True)
cache=np.zeros(10004480,dtype=bool);cache[np.fromfile(p/'modeled_cache.bin',np.uint32)]=True
truth=np.load(p/'exact_l2_ids.npy')[512:4608]
reference=np.fromfile(p/'bang_test_B4096.ids',np.uint64).reshape(4096,10)
summaries=[];perbatch=[]
for b in [64,128,256,512,1024,2048,4096]:
    pred=np.fromfile(p/f'bang_test_B{b}.ids',np.uint64).reshape(4096,10)
    assert np.array_equal(pred,reference), 'Batch output changed: collect per-batch traces before modeling'
    recall=np.mean([len(set(v)&set(g))/10 for v,g in zip(pred,truth)])
    timing=np.genfromtxt(p/f'bang_test_B{b}.timing.csv',delimiter=',',names=True)
    times=timing['ms'][timing['rep']>=0]
    models=[]
    for start in range(0,4096,b):
        chunk=a[:,start:start+b];seen=set();cold=[];refs=0;perquery=np.zeros(b,dtype=np.uint32)
        for r in chunk:
            valid=r!=0xffffffff;nodes=r[valid];refs+=len(nodes)
            noncached=nodes[~cache[nodes]]
            # Every requested record can remain in the modeled full-node staging
            # pool until this batch completes; its capacity was charged above.
            miss=set(map(int,noncached))-seen;seen.update(map(int,noncached));cold.append(len(miss))
            perquery[valid]+=~cache[nodes]
        cold=np.array(cold);waves=int(np.count_nonzero(cold));bytes_read=int(cold.sum())*4096
        row={'batch':b,'offset':start,'node_references':refs,'cold_unique_pages':int(cold.sum()),'cold_rounds':waves,
             'max_query_uncached_rounds':int(perquery.max()),'hbf_bw_ms':bytes_read/3e12*1e3,
             'all_cold_no_dedup_bw_ms':refs*4096/3e12*1e3}
        for tau in [0.1,1,5,10]:
            # Optimistic unlimited-concurrency, globally barriered read-only model.
            row[f'hbf_readonly_tau{tau:g}us_ms']=float(np.maximum(cold*4096/3e12,np.where(cold>0,tau*1e-6,0)).sum()*1e3)
        perbatch.append(row);models.append(row)
    summary={'batch':b,'recall10':float(recall),'measured_host_gpu_e2e_median_ms':float(np.median(times)),
             **{k:float(np.mean([r[k] for r in models])) for k in models[0] if k not in ['batch','offset']}}
    summaries.append(summary)
for name,data in [('summary.csv',summaries),('read_models.csv',perbatch)]:
    with open(p/name,'w') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
json.dump({'raw_graph_cache_budget_bytes':budget,'max_batch_full_node_staging_bytes':stage,
           'modeled_fixed_cache_nodes':int(cache.sum()),'modeled_fixed_cache_bytes_including_lookup':int(cache.sum())*2316,
           'cache_implemented_in_BANG':False,'HBF_measured':False,
           'trace_scope':'B4096 parent trace partitioned into smaller batches; validate query invariance separately',
           'model':'3e12 B/s, 4096-byte node pages; BFS fixed cache; intra-batch retention; no calibrated bank, latency, or ingress model'},
          open(p/'model_manifest.json','w'),indent=2)
print(json.dumps(summaries,indent=2))

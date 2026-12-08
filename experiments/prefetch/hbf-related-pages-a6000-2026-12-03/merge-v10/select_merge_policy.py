import json,statistics as st
from pathlib import Path
p=Path(__file__).resolve().parent
rows=[json.loads(l) for l in (p/'merge_bench.jsonl').open()]
groups={}
for r in rows:
 cap=256
 while cap<r['keys']:cap*=2
 groups.setdefault(cap,[]).append(r)
table=[];cfg=[]
for power in range(8,18):
 cap=2**power;rs=groups.get(cap,[])
 if rs:
  costs=[st.mean(st.median(r[f]) for r in rs) for f in ['faiss_us','radix_us','hybrid_us']]
  best=min(range(3),key=lambda i:costs[i]);mode=best if costs[best]<.9*costs[0] else 0
 else:costs=[];mode=0 if cap<=4096 else 2
 cfg.append('%d %d'%(cap,mode));table.append(dict(cap=cap,development_waves=len(rs),mean_median_us=costs,mode=mode))
(p/'merge_policy.cfg').write_text('\n'.join(cfg)+'\n')
(p/'merge_policy_selection.json').write_text(json.dumps(dict(policy=table,rule='Prefer single CTA unless another method is >10% faster on development waves; no evaluation queries used',modes=['faiss_single','radix_recursive','radix_then_faiss']),indent=2))
print(json.dumps(table,indent=2))

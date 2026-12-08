from pathlib import Path
from collections import Counter
import json,numpy as np
D=Path(__file__).resolve().parent;P=D.parent;n=10000000
z=np.load(P/'layout_train_paths.npz');perm=z['perm'];inv=z['inv'];nodes=[5030832,2027250,2787543,5817468]
pages={int(inv[v]//3):perm[int(inv[v]//3)*3:int(inv[v]//3)*3+3].tolist() for v in nodes}
seeds=[v[0] for v in pages.values()];targetnodes=set(sum(list(pages.values()),[]));freq=Counter();weights={v:Counter() for v in seeds};counts={v:Counter() for v in seeds};cross={v:Counter() for v in seeds};same={v:Counter() for v in seeds}
for f in sorted(P.glob('train_trace_*.npz')):
 tr=np.load(f)['trace']
 for v in targetnodes:freq[v]+=int((tr==v).sum())
 for v in seeds:
  rows,cols=np.where(tr==v)
  for rr,cc in zip(rows,cols):
   for dd in range(-8,9):
    j=cc+dd
    if dd==0 or j<0 or j>=tr.shape[1]:continue
    b=int(tr[rr,j])
    if b>=n:continue
    weights[v][b]+=840//abs(dd);counts[v][b]+=1
    (same if cc//4==j//4 else cross)[v][b]+=1
out=[]
for page,vs in pages.items():
 seed=vs[0];available=[(v,w) for v,w in weights[seed].items() if inv[v]>=page*3 and v!=seed];available.sort(key=lambda t:(-t[1],t[0]))
 out.append(dict(page=page,members=vs,expansion_frequency={str(v):freq[v] for v in vs},seed=seed,pair_stats=[dict(other=v,weight=weights[seed][v],occurrences=counts[seed][v],same_training_wave=same[seed][v],cross_training_wave=cross[seed][v]) for v in vs[1:]],top_available_affinity=available[:8]))
(D/'page_training.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))

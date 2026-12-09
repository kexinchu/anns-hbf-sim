from pathlib import Path
import json,numpy as np,hashlib
rows=[]
gt=np.fromfile('inputs/validation_gt.i64',dtype='<i8').reshape(-1,10)
for bits in [4,6]:
 for p in sorted(list(Path(f'validation_b{bits}').glob('*.i64'))+list(Path(f'validation32_b{bits}').glob('*.i64'))):
  ids=np.fromfile(p,dtype='<i8').reshape(-1,10);assert ids.shape==gt.shape
  x=np.genfromtxt(p.with_suffix('.csv'),delimiter=',',names=True)
  recall=np.array([len(set(v)&set(g))/10 for v,g in zip(ids,gt)])
  m,pr,B=p.stem.split('_')
  rows.append(dict(method='author_rabitq',refine32='validation32' in str(p),bits=bits,mode=int(m[1:]),nprobe=int(pr[1:]),batch=int(B[1:]),recall=float(recall.mean()),good_fraction=float((recall>=.9).mean()),mean_us=float(x['wall_us'].mean()),qualified=bool(recall.mean()>=.95 and (recall>=.9).mean()>=.9),result=str(p)))
for pq in [40,100,128]:
 p=Path(f'cuvs_validation_pq{pq}.json')
 if p.exists():
  for r in json.loads(p.read_text()):rows.append(dict(method='cuvs_ivfpq',**r))
best={}
for method in ['author_rabitq','cuvs_ivfpq']:
 feasible=[r for r in rows if r['method']==method and r['qualified']]
 best[method]=min(feasible,key=lambda r:r['mean_us']) if feasible else None
out=dict(scope='Validation-only selection; no test outcomes read',rows=rows,best=best)
Path('validation_summary.json').write_text(json.dumps(out,indent=2));Path('frozen_selection.json').write_text(json.dumps(best,indent=2));print(json.dumps(best,indent=2))

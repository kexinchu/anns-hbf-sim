import json,time,hashlib
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;ev=json.loads((D/'evaluation.json').read_text());gt=np.load(D/'eval_gt.npz')['ids'][2048:];names=['graph_bnp','train_paths','local','rule'];ls=[48,64,80,96,112,128,160,192];v={};arrays={}
for name in names:
 rows=[]
 for L in ls:
  z=np.load(D/f'eval_test_{name}_L{L}.npz');r=np.array([len(set(a)&set(b))/10 for a,b in zip(z['answers'],gt)]);rows.append(np.column_stack([r,z['stats'][:,:5]]));arrays[(name,L)]=(z['answers'],z['stats'])
 v[name]=np.array(rows)
def at(means):
 candidates=[]
 for i in range(len(ls)-1):
  a,b=means[i,0],means[i+1,0]
  if a<=.95<=b and b>a:
   w=(.95-a)/(b-a);val=(1-w)*means[i]+w*means[i+1];candidates.append((val[1],val,dict(lowL=ls[i],highL=ls[i+1],high_weight=float(w))))
 if not candidates:return None
 _,val,meta=min(candidates,key=lambda c:c[0]);return val,meta
points={};point_arrays={}
for name in names:
 z=at(v[name].mean(1));assert z is not None,name;a,info=z;point_arrays[name]=a;points[name]=dict(zip(['recall','pages','rounds','scored','extras','expanded'],map(float,a)));points[name].update(info)
rng=np.random.default_rng(20261210);boot={n:[] for n in names};fail=0
for k in range(2000):
 ids=rng.integers(0,len(gt),len(gt));z={n:at(a[:,ids,:].mean(1)) for n,a in v.items()}
 if any(a is None for a in z.values()):fail+=1;continue
 for n in names:boot[n].append(z[n][0])
boot={n:np.array(a) for n,a in boot.items()};comparisons={}
for ca,co in [('rule','local'),('rule','graph_bnp'),('rule','train_paths'),('local','graph_bnp'),('train_paths','graph_bnp')]:
 row={}
 for j,k in enumerate(['recall','pages','rounds','scored','extras','expanded']):
  delta=boot[ca][:,j]-boot[co][:,j];rel=boot[ca][:,j]/boot[co][:,j]-1
  row[k]=dict(difference=float(point_arrays[ca][j]-point_arrays[co][j]),difference_ci95=np.quantile(delta,[.025,.975]).tolist(),relative_change=float(point_arrays[ca][j]/point_arrays[co][j]-1),relative_ci95=np.quantile(rel,[.025,.975]).tolist())
 comparisons[ca+'_vs_'+co]=row
sameL=[]
for i,L in enumerate(ls):
 a,sa=arrays[('rule',L)];b,sb=arrays[('local',L)];dr=v['rule'][i,:,0]-v['local'][i,:,0];ds=sa-sb
 sameL.append(dict(L=L,changed_answers=int(np.any(a!=b,axis=1).sum()),changed_stats=int(np.any(sa!=sb,axis=1).sum()),recall_delta=float(dr.mean()),mean_stats_delta=ds.mean(0).tolist(),queries_fewer_waves=int((ds[:,1]<0).sum()),queries_more_waves=int((ds[:,1]>0).sum()),queries_fewer_pages=int((ds[:,0]<0).sum()),queries_more_pages=int((ds[:,0]>0).sum())))

out=dict(points=points,comparisons=comparisons,sameL_rule_vs_local=sameL,selected_test=[r for r in ev['rows'] if r['split']=='test' and r['L']==ev['selected'][r['layout']]],bootstrap=dict(attempted=2000,valid=2000-fail,failed_crossing=fail))
(D/'analysis.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))

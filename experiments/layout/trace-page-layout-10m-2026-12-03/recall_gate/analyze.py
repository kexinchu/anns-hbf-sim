import json,time,hashlib
from pathlib import Path
import numpy as np
D=Path("/dev/shm/kec23008_recall_gate_20261203");opt=json.loads((D/'optimization_summary.json').read_text());ev=json.loads((D/('evaluation_all.json' if (D/'evaluation_all.json').exists() else 'evaluation.json')).read_text());gt=np.load(D/'eval_gt.npz')['ids'][2048:];names=['graph_bnp','train_paths','exact_old','exact_reserved','old','reserved'];names+=['diagnostic_rank0'] if (D/'diagnostic.json').exists() else [];ls=[48,64,80,96,112,128,160,192];v={};arrays={}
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
for ca,co in [('reserved','old'),('reserved','train_paths'),('old','train_paths'),('train_paths','graph_bnp'),('reserved','exact_reserved'),('old','exact_old')]+([('diagnostic_rank0','train_paths')] if 'diagnostic_rank0' in names else []):
 row={}
 for j,k in enumerate(['recall','pages','rounds','scored','extras','expanded']):
  delta=boot[ca][:,j]-boot[co][:,j];rel=boot[ca][:,j]/boot[co][:,j]-1
  row[k]=dict(difference=float(point_arrays[ca][j]-point_arrays[co][j]),difference_ci95=np.quantile(delta,[.025,.975]).tolist(),relative_change=float(point_arrays[ca][j]/point_arrays[co][j]-1),relative_ci95=np.quantile(rel,[.025,.975]).tolist())
 comparisons[ca+'_vs_'+co]=row
sameL=[]
for i,L in enumerate(ls):
 a,sa=arrays[('reserved',L)];b,sb=arrays[('old',L)];ds=sa-sb
 sameL.append(dict(L=L,changed_answers=int(np.any(a!=b,axis=1).sum()),mean_stats_delta=ds.mean(0).tolist(),fewer_rounds=int((ds[:,1]<0).sum()),more_rounds=int((ds[:,1]>0).sum()),recall_delta=float((v['reserved'][i,:,0]-v['old'][i,:,0]).mean())))
out=dict(points=points,comparisons=comparisons,sameL_reserved_vs_old=sameL,selected_test=[r for r in ev['rows'] if r['split']=='test' and r['L']==ev['selected'][r['layout']]],bootstrap_valid=2000-fail)
if 'diagnostic_rank0' in names:
 diag=[]
 for i,L in enumerate(ls):
  da,ds=arrays[('diagnostic_rank0',L)];ba,bs=arrays[('train_paths',L)];delta=ds-bs;rd=v['diagnostic_rank0'][i,:,0]-v['train_paths'][i,:,0]
  diag.append(dict(L=L,changed_ordered_answers=int(np.any(da!=ba,axis=1).sum()),changed_answer_sets=int(np.any(np.sort(da,axis=1)!=np.sort(ba,axis=1),axis=1).sum()),recall_delta=float(rd.mean()),queries_recall_up=int((rd>0).sum()),queries_recall_down=int((rd<0).sum()),fewer_rounds=int((delta[:,1]<0).sum()),more_rounds=int((delta[:,1]>0).sum()),mean_stats_delta=delta.mean(0).tolist()))
 out['diagnostic_sameL_vs_train']=diag
detail={};source_rows=np.load(D/'eval_source_rows.npy')[2048:]
for ca,co in [('reserved','old'),('reserved','train_paths'),('old','train_paths'),('reserved','exact_reserved'),('old','exact_old')]:
 rows=[]
 for i,L in enumerate(ls):
  aa,sa=arrays[(ca,L)];bb,sb=arrays[(co,L)];delta=sa-sb;h1=np.rint(v[ca][i,:,0]*10).astype(int);h0=np.rint(v[co][i,:,0]*10).astype(int);dh=h1-h0;changed=np.flatnonzero(np.any(np.sort(aa,axis=1)!=np.sort(bb,axis=1),axis=1))
  rows.append(dict(L=L,recall_up=int((dh>0).sum()),recall_down=int((dh<0).sum()),delta_hits=int(dh.sum()),fewer_rounds=int((delta[:,1]<0).sum()),more_rounds=int((delta[:,1]>0).sum()),mean_stats_delta=delta.mean(0).tolist(),quality_changes=[dict(test_query=int(j),source_row=int(source_rows[j]),before_hits=int(h0[j]),after_hits=int(h1[j]),delta_pages=float(delta[j,0]),delta_rounds=float(delta[j,1])) for j in changed]))
 detail[ca+'_vs_'+co]=rows
out['per_query_comparisons']=detail
(D/'analysis.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))

import json,time,hashlib
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;opt=json.loads((D/'optimization_summary.json').read_text());ev=json.loads((D/'evaluation.json').read_text());gt=np.load(D/'eval_gt.npz')['ids'][2048:];names=['graph_bnp','train_paths','optimized'];ls=[48,64,80,96,112,128,160,192];v={};arrays={}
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
for ca,co in [('optimized','train_paths'),('optimized','graph_bnp'),('train_paths','graph_bnp')]:
 row={}
 for j,k in enumerate(['recall','pages','rounds','scored','extras','expanded']):
  delta=boot[ca][:,j]-boot[co][:,j];rel=boot[ca][:,j]/boot[co][:,j]-1
  row[k]=dict(difference=float(point_arrays[ca][j]-point_arrays[co][j]),difference_ci95=np.quantile(delta,[.025,.975]).tolist(),relative_change=float(point_arrays[ca][j]/point_arrays[co][j]-1),relative_ci95=np.quantile(rel,[.025,.975]).tolist())
 comparisons[ca+'_vs_'+co]=row
sameL=[]
for i,L in enumerate(ls):
 a,sa=arrays[('optimized',L)];b,sb=arrays[('train_paths',L)];dr=v['optimized'][i,:,0]-v['train_paths'][i,:,0];ds=sa-sb
 sameL.append(dict(L=L,changed_answers=int(np.any(a!=b,axis=1).sum()),changed_stats=int(np.any(sa!=sb,axis=1).sum()),recall_delta=float(dr.mean()),mean_stats_delta=ds.mean(0).tolist(),queries_fewer_waves=int((ds[:,1]<0).sum()),queries_more_waves=int((ds[:,1]>0).sum()),queries_fewer_pages=int((ds[:,0]<0).sum()),queries_more_pages=int((ds[:,0]>0).sum())))
# Independent audit of all final query page sets, retain exact affected-query coverage.
bo=np.load(D/'base_query_offsets.npy');fo=np.load(D/'final_query_offsets.npy');bp=np.memmap(D/'base_pages.u32','u4',mode='r');fp=np.memmap(D/'final_pages.u32','u4',mode='r');changed=[]
for qi in range(100000):
 if not np.array_equal(bp[int(bo[qi]):int(bo[qi+1])],fp[int(fo[qi]):int(fo[qi+1])]):changed.append(qi)
np.save(D/'final_changed_page_queries.npy',changed)
initial=np.load(D.parent/'layout_train_paths.npz')['perm'];optimized=np.load(D/'layout_optimized.npz')['perm'];positions=np.flatnonzero(initial!=optimized)
train0=np.load(D/'base_stats.npz')['stats'];train1=np.load(D/'final_stats.npz')['stats'];td=train1-train0
training_change=dict(changed_node_positions=len(positions),changed_physical_pages=len(np.unique(positions//3)),queries_fewer_rounds=int((td[:,1]<0).sum()),queries_more_rounds=int((td[:,1]>0).sum()),queries_fewer_pages=int((td[:,0]<0).sum()),queries_more_pages=int((td[:,0]>0).sum()),max_round_increase=float(td[:,1].max()),max_round_decrease=float(td[:,1].min()))
files={}
for pat in ['*.py','*.cpp','*.so','PROTOCOL.md','layout_optimized.npz']:
 for p in D.glob(pat):files[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
out=dict(training_change=training_change,points=points,comparisons=comparisons,sameL_optimized_vs_train=sameL,selected_test=[r for r in ev['rows'] if r['split']=='test' and r['L']==ev['selected'][r['layout']]],bootstrap=dict(attempted=2000,valid=2000-fail,failed_crossing=fail,scope='paired query bootstrap; fixed trained layouts; retrospective .95 curve interpolation,not a measured deployment setting'),training_page_set_changed_queries=len(changed),artifact_bytes={p.name:p.stat().st_size for p in D.glob('*.u32')},source_sha256=files)
(D/'analysis.json').write_text(json.dumps(out,indent=2));print(json.dumps(dict(points=points,comparisons=comparisons,sameL=sameL),indent=2))

"""Matched-recall curve interpolation; paired bootstrap refits the crossing."""
import json
import numpy as np
from runner import P
F=P/'followup';final=json.loads((F/'final.json').read_text());gt=np.load(F/'gt.npz')['ids'][4096:]
n=len(gt);names=['original','graph_bnp','train_paths','graph_bnp_nodeonly'];ls=[80,96,112,128,144,160,192,256]
# columns recall,pages,rounds,scored,extras,expanded
if (F/'wide.json').exists():names+=['graph_bnp_w16','train_paths_w16']
Ls={name:([64]+ls if name.endswith('w16') else ls) for name in names}
values={}
for name in names:
 allv=[]
 for L in Ls[name]:
  z=np.load(F/f'test_{name}_L{L}.npz');r=np.array([len(set(a)&set(b))/10 for a,b in zip(z['answers'],gt)])
  allv.append(np.column_stack([r,z['stats'][:,:5]]))
 values[name]=np.array(allv)
def interpolate(means,grid,target=.95):
 candidates=[]
 for i in range(len(grid)-1):
  r0,r1=means[i,0],means[i+1,0]
  if r0<=target<=r1 and r1>r0:
   w=(target-r0)/(r1-r0);v=(1-w)*means[i]+w*means[i+1]
   candidates.append((v[1],v,i,w))
 if not candidates:return None
 _,v,i,w=min(candidates,key=lambda z:z[0]);return v,dict(low_L=grid[i],high_L=grid[i+1],high_weight=float(w))
point={};details={}
for name in names:
 v,info=interpolate(values[name].mean(1),Ls[name]);point[name]=v;details[name]=dict(zip(['recall','pages','rounds','scored','extras','expanded'],map(float,v)));details[name].update(info)
rng=np.random.default_rng(20261205);boot={name:[] for name in names};failures=0
for b in range(2000):
 idx=rng.integers(0,n,n);result={name:interpolate(a[:,idx,:].mean(1),Ls[name]) for name,a in values.items()}
 if any(v is None for v in result.values()):failures+=1;continue
 for name in names:boot[name].append(result[name][0])
boot={k:np.array(v) for k,v in boot.items()}
comparisons={}
pairs= [('train_paths','graph_bnp'),('train_paths','original'),('graph_bnp','graph_bnp_nodeonly'),('train_paths','graph_bnp_nodeonly')]
if 'train_paths_w16' in names:pairs += [('train_paths_w16','graph_bnp_w16'),('graph_bnp_w16','graph_bnp'),('train_paths_w16','train_paths')]
for candidate,control in pairs:
 a=point[candidate];b=point[control];out={}
 for j,k in enumerate(['recall','pages','rounds','scored','extras','expanded']):
  out[k]=dict(difference=float(a[j]-b[j]),difference_ci95=np.quantile(boot[candidate][:,j]-boot[control][:,j],[.025,.975]).tolist())
  if b[j]!=0:out[k].update(relative_change=float(a[j]/b[j]-1),relative_ci95=np.quantile(boot[candidate][:,j]/boot[control][:,j]-1,[.025,.975]).tolist())
 comparisons[candidate+'_vs_'+control]=out
out=dict(target_recall=.95,method='retrospective adjacent-L piecewise linear interpolation, equivalent expected costs of query-independent parameter mixtures; not a measured single configuration;2000 paired query bootstrap crossings refit;fixed layout',bootstrap_failures=failures,points=details,comparisons=comparisons,selected_test=[r for r in final['rows'] if r['split']=='test' and r['L']==final['selected'][r['layout']]])
(F/'analysis.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))

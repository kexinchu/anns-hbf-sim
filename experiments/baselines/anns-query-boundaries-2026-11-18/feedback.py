import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import json,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
z=np.load(ROOT/'index_arrays.npz');Q=z['queries'];GT=z['gt'];coarse=z['coarse'];route=z['route']
P=[8,16,32,64];R=[32,64,128,256,512,1024];actions=[(p,r) for p in P for r in R]
def pages(ids):
 begin=8+ids.astype('i8')*512
 return np.unique(np.r_[begin//4096,(begin+511)//4096])
Y=[];SCAN=[];PAGE=[];FBPAGE=[];F=[];FF=[];selections=[];pilots=[]
for qi in range(256):
 t=np.load(ROOT/'traces'/f'q{qi:03d}.npz');ids=t['ids'];a=t['approx'];d=t['exact'];ends=t['ends']
 n=int(ends[7]);rank=np.lexsort((ids[:n],a[:n]));pilot=rank[:32];pilotids=ids[pilot];pilots.append(pilotids)
 aq=a[rank[:128]].astype('f8');ex=d[pilot].astype('f8');scale=max(1.,float(aq[9]));ed=np.sort(ex)
 feats=np.r_[coarse[qi,[0,1,3,7,15,31,63]]/scale,aq[[0,9,31,63,127]]/scale,
              [np.min(a[(0 if j==0 else ends[j-1]):ends[j]])/scale for j in range(8)],
              np.array([ends[j] for j in [7,15,31,63]])/100000.]
 ferr=np.r_[ed[[0,9,19,31]]/scale,np.mean(ex-a[pilot])/scale,np.std(ex-a[pilot])/scale,
              np.quantile((ex-a[pilot])/scale,[.1,.5,.9])]
 F.append(feats);FF.append(np.r_[feats,ferr]);yy=[];ss=[];pp=[];fp=[];sel=[]
 for p in P:
  end=int(ends[p-1]);rr=np.lexsort((ids[:end],a[:end]))[:max(R)]
  for r in R:
   chosen=rr[:r];w=chosen[np.lexsort((ids[chosen],d[chosen]))[:10]]
   yy.append(float(np.isin(ids[w],GT[qi]).sum()/10));ss.append(end)
   pp.append(len(pages(ids[chosen])));fp.append(len(pages(np.r_[ids[chosen],pilotids])))
   sel.append(ids[chosen])
 Y.append(yy);SCAN.append(ss);PAGE.append(pp);FBPAGE.append(fp);selections.append(sel)
Y=np.array(Y);SCAN=np.array(SCAN);PAGE=np.array(PAGE);FBPAGE=np.array(FBPAGE);F=np.array(F);FF=np.array(FF)
np.savez_compressed(ROOT/'feedback_surface.npz',recall=Y,scanned=SCAN,pages=PAGE,feedback_pages=FBPAGE,features=F,feedback_features=FF,actions=actions)
train=np.arange(96);cal=np.arange(96,128);test=np.arange(128,256)
def predict(features):
 mu=features[train].mean(0);sd=features[train].std(0);sd[sd<1e-8]=1
 x=np.c_[np.ones(256),(features-mu)/sd];pen=np.eye(x.shape[1])*10.;pen[0,0]=0
 w=np.linalg.solve(x[train].T@x[train]+pen,x[train].T@Y[train]);return np.clip(x@w,0,1)
preds={'no_feedback':predict(F),'exact_feedback32':predict(FF)}
result=dict(scope='work-count trace replay; offline exact labels; no end-to-end timing claim',split=dict(train=[0,95],calibration=[96,127],test=[128,255]),model='multioutput ridge alpha10 fixed, no heldout fitting',actions=actions,raw_layout='8-byte header; 512-byte float32 records; count both pages of straddling records',runs=[])
choices={};ratios=[16,64,256,1024]
def summary(idx,sel,cost,pg):
 return dict(recall=float(Y[idx,sel].mean()),mean_scanned=float(SCAN[idx,sel].mean()),mean_pages=float(pg[idx,sel].mean()),cost=float(cost[idx,sel].mean()),fraction_query_recall_ge95=float(np.mean(Y[idx,sel]>=.95)))
for ratio in ratios:
 for name,pred in preds.items():
  pg=FBPAGE if name=='exact_feedback32' else PAGE;cost=SCAN/ratio+pg
  trial=[]
  for threshold in np.arange(.75,1.001,.005):
   # If no state predicted sufficient, use the state with highest prediction (then lowest cost).
   eligible=pred>=threshold
   score=np.where(eligible,cost,np.inf)
   ch=score.argmin(1);bad=~eligible.any(1)
   ch[bad]=np.argmax(pred[bad]-cost[bad]*1e-9,axis=1)
   m=summary(cal,ch[cal],cost,pg);trial.append((m['recall']>=.95,m['cost'],threshold,ch,m))
  feasible=[t for t in trial if t[0]]
  best=min(feasible,key=lambda t:t[1]) if feasible else max(trial,key=lambda t:t[4]['recall'])
  ch=best[3];choices[f'{name}_{ratio}']=ch.tolist()
  result['runs'].append(dict(name=name,codes_per_page_cost=ratio,calibration_feasible=bool(feasible),threshold=float(best[2]),calibration=best[4],heldout=summary(test,ch[test],cost,pg)))
 cost=SCAN/ratio+PAGE
 eligible=np.flatnonzero(Y[cal].mean(0)>=.95)
 best=int(eligible[np.argmin(cost[cal][:,eligible].mean(0))]) if len(eligible) else int(Y[cal].mean(0).argmax())
 choices[f'static_{ratio}']=[best]*256
 result['runs'].append(dict(name='calibrated_static',codes_per_page_cost=ratio,action=actions[best],calibration_feasible=bool(len(eligible)),heldout=summary(test,np.full(len(test),best),cost,PAGE)))
 # Hindsight target equals each query's chosen static result, not aggregate recall gaming.
 target=Y[np.arange(256),best];eligible=Y>=target[:,None];oracle=np.where(eligible,cost,np.inf).argmin(1)
 result['runs'].append(dict(name='hindsight_same_or_better_per_query_static_recall',codes_per_page_cost=ratio,heldout=summary(test,oracle[test],cost,PAGE)))
result['static_surface']=[dict(action=act,dev_recall=float(Y[:128,j].mean()),test_recall=float(Y[128:,j].mean()),mean_pages=float(PAGE[128:,j].mean()),mean_scanned=float(SCAN[128:,j].mean())) for j,act in enumerate(actions)]
(ROOT/'feedback_summary.json').write_text(json.dumps(result,indent=2));(ROOT/'feedback_choices.json').write_text(json.dumps(choices))
# Selected request IDs preserved for a physical-I/O validation, no future labels included.
out={}
for name in ['static_256','no_feedback_256','exact_feedback32_256']:
 for qi in test:
  out[f'{name}_q{qi}']=selections[qi][choices[name][qi]]
  if name.startswith('exact'):out[f'pilot_q{qi}']=pilots[qi]
np.savez_compressed(ROOT/'selected_reads.npz',**out)
print(json.dumps(result['runs'],indent=2),flush=True)

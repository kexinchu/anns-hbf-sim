from pathlib import Path
import socket,sys,json
from collections import Counter
assert socket.gethostname().startswith('cloudsys')
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R));from remote_experiment import load,maps
D=R/'residual_analysis';qs=load('fresh',256);sel=json.loads((R/'remote_frozen_selection.json').read_text())['selections'];out={}
for layout in ['gorder','porder']:
 vp,banks=maps(layout);rec=sel[layout]['16']['pq'];order=__import__('numpy').load(R/f'{layout}_train_hot_order.npy');pins=set(map(int,order[:rec['cache_plan']['pinned_pages']]));counts=Counter();qrows=[]
 for q in qs:
  expose={};needed={};qr=Counter()
  for wi,(a,b) in enumerate(zip(q['predictions'],q['frontier_predictions'])):
   for g in a+b:
    for v in g:
     p=int(vp[v])
     if p not in pins:expose.setdefault(p,wi)
  for wi,w in enumerate(q['demands']):
   for v in w:
    p=int(vp[v])
    if p not in pins:needed.setdefault(p,wi)
  for p,wi in needed.items():
   if p not in expose:label='no_candidate_exposure'
   else:
    lead=wi-expose[p];label='lead_ge2' if lead>=2 else ('lead1' if lead==1 else ('same_wave' if lead==0 else 'exposed_after_first_demand'))
   counts[label]+=1;qr[label]+=1
  qrows.append(dict(query_id=q['query_id'],counts=dict(qr)))
 out[layout]={'first_needed_unique_pages':dict(counts),'queries':qrows,'cache_plan':rec['cache_plan'],'scope':'first demand of each unpinned physical page vs earliest neighbor-address exposure among current queue and frontier; excludes pin hits, respects existing causal traces'}
(D/'page_exposure_audit.json').write_text(json.dumps(out,indent=2));print({k:v['first_needed_unique_pages'] for k,v in out.items()})

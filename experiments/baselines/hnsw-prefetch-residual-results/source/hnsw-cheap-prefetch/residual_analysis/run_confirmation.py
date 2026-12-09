"""Frozen configurations on the untouched 527-query confirmation set; remote only."""
import socket,sys,json,hashlib,multiprocessing as mp,importlib
from pathlib import Path
assert socket.gethostname().startswith('cloudsys') or socket.gethostname().split('.')[0]=='kexin-server'
R=Path(__file__).resolve().parent;BASE=R.parent;sys.path.insert(0,str(BASE))
import numpy as np
import remote_experiment as E
F=Path(sys.argv[1]).resolve();frozen=json.loads(F.read_text());OUT=R/'confirmation527_results.json'
assert not OUT.exists(),'do not overwrite confirmation'
C=importlib.import_module(frozen.get('module','candidate_twophase_experiment'))
DATA=E.load('confirmation527');FLAT=E.load_scores('confirmation527','pq8t')
assert len(DATA)==527
meta=json.loads((BASE/'confirmation527_trace_metadata.json').read_text())
assert meta['freeze_sha256']==hashlib.sha256(F.read_bytes()).hexdigest()
def run(job):
 layout,label,entry=job;pp=Path(entry['profile_path']);pp=pp if pp.is_absolute() else BASE/pp
 profile=json.loads(pp.read_text());s=entry['spec']
 result=C.evaluate(DATA,'confirmation527',layout,s,profile,None if s['method']=='ordinary' else FLAT)
 result['query_ids']=[q['query_id'] for q in DATA];result['profile_sha256']=hashlib.sha256(pp.read_bytes()).hexdigest()
 return layout,label,result
jobs=[]
for layout,entries in frozen['selections'].items():
 for label in ['ordinary','candidate']:jobs.append((layout,label,entries[label]))
old=json.loads((BASE/'remote_frozen_selection.json').read_text())['selections']
for layout in ['gorder','porder']:
 s={k:v for k,v in old[layout]['16']['pq'].items() if k not in ['ledger','cache_plan','validation_us']}
 jobs.append((layout,'old_pq_reference',dict(spec=s,profile_path=str(BASE/'gpu_cost_profile_optimized_frozen.json'))))
out=dict(host=socket.gethostname(),freeze_path=str(F),freeze_sha256=meta['freeze_sha256'],trace_metadata=meta,results={})
with mp.get_context('fork').Pool(4) as p:
 for layout,label,res in p.imap_unordered(run,jobs):
  out['results'].setdefault(layout,{})[label]=res
  OUT.write_text(json.dumps(out))
  print(layout,label,res['summary']['time_us'],flush=True)
# Reuse previously frozen full-pool oracle parameters; no confirmation-set tuning.
import remote_oracle_controls as O
from budget import pinned_mask,filter_pinned
refs=json.loads((BASE/'remote_oracle_budget_frozen.json').read_text())['selections']
profile=json.loads((BASE/'gpu_cost_profile_optimized_frozen.json').read_text())
ec=dict(profile['exact_cache']);ec['common_by_count_us']=profile['common_exact']['warm_by_count_us']
for layout in ['gorder','porder']:
 vp,banks=E.maps(layout);order=np.load(BASE/f'{layout}_train_hot_order.npy')
 rec=refs[layout]['16']['full_pool'];mask=pinned_mask(order,rec['cache_plan']['pinned_pages'])
 qs=O.prepare(DATA,vp,mask)
 result=O.run(qs,vp,banks,rec['cache_plan'],rec['horizon'],rec['budget'],ec,rec['kind'],mask if rec['early_exact'] else None)
 result['frozen_selection']=rec;out['results'][layout]['oracle_full_pool']=result
 OUT.write_text(json.dumps(out));print(layout,'oracle',result['summary']['time_us'],flush=True)
stats={}
for layout,results in out['results'].items():
 b=np.array([r['time_us'] for r in results['ordinary']['rows']])
 c=np.array([r['time_us'] for r in results['candidate']['rows']])
 o=np.array([r['time_us'] for r in results['oracle_full_pool']['rows']])
 rng=np.random.default_rng(20261116);delta=b-c
 boots=[];captures=[]
 for _ in range(5000):
  ix=rng.integers(0,len(b),len(b));boots.append(float(delta[ix].mean()))
  den=float((b[ix]-o[ix]).mean());captures.append(float(delta[ix].mean()/den) if den>0 else np.nan)
 stats[layout]=dict(ordinary_us=float(b.mean()),candidate_us=float(c.mean()),oracle_us=float(o.mean()),saved_us=float(delta.mean()),saved_pct=float(100*delta.mean()/b.mean()),saved_ci95_us=np.quantile(boots,[.025,.975]).tolist(),oracle_capture=float(delta.mean()/(b-o).mean()),capture_ci95=np.nanquantile(captures,[.025,.975]).tolist(),wins=int((delta>0).sum()),queries=len(b))
out['paired_statistics']=stats;out['complete']=True;OUT.write_text(json.dumps(out))
(R/'confirmation527_summary.json').write_text(json.dumps(stats,indent=2));print(json.dumps(stats,indent=2),flush=True)

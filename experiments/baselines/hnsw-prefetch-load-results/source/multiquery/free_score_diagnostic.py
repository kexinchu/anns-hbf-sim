import socket
assert socket.gethostname().startswith(('cloudsys','kexin-server'))
import json,multiprocessing as mp,hashlib
from pathlib import Path
from shared_adapter import run_case
D=Path(__file__).resolve().parent;R=D.parent;OUT=D/'free_score_diagnostic';OUT.mkdir(exist_ok=True)
def one(job):
 name,args=job;p=OUT/(name+'.json')
 if p.exists():return name
 r=run_case(**args);p.write_text(json.dumps(r));return name
if __name__=='__main__':
 g=json.loads((D/'shared_gpu_final_profile.json').read_text())
 for kind in ['prep','score']:
  g['services'][kind]['duration_us_by_batch']={k:0. for k in g['services'][kind]['duration_us_by_batch']}
 gp=OUT/'free_gpu_profile.json';gp.write_text(json.dumps(g))
 p=json.loads((R/'gpu_candidate_no_gate_profile.json').read_text())
 for m in p['models'].values():
  for k in list(m):
   if 'prep_us' in k or 'score_select_us_perwave' in k:
    m[k]={x:0. for x in m[k]} if isinstance(m[k],dict) else 0.
 pp=OUT/'free_policy_profile.json';pp.write_text(json.dumps(p))
 f=json.loads((D/'load_tuning/frozen_selection_refined.json').read_text());jobs=[]
 for rec in f['selection']:
  c=rec['cell']
  if c['gpu_mode']!='dispatch_microbatch_max32' or c['rate'] not in [16000,24000]:continue
  for seed in [20261119,20261120]:
   name=f"{c['layout']}_{c['rate']}_{seed}"
   args=dict(split='confirmation527',layout=c['layout'],spec=rec['candidate']['spec'],gpu_mode=c['gpu_mode'],rate=c['rate'],seed=seed,warmup_cycles=1,measure_cycles=4,gpu_profile_path=str(gp),policy_profile_path=str(pp))
   jobs.append((name,args))
 (OUT/'frozen_plan.json').write_text(json.dumps({'scope':'conditional zero prep/score cost, same predicted targets, code memory and physical HBF budget; timing/readiness feedback retained; not deployable','jobs':jobs},indent=2))
 with mp.get_context('fork').Pool(8) as pool:
  for i,name in enumerate(pool.imap_unordered(one,jobs),1):print(i,len(jobs),name,flush=True)
 print('COMPLETE',flush=True)

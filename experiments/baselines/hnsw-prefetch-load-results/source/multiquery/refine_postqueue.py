import socket
assert socket.gethostname().startswith(('cloudsys','kexin-server'))
import json,time
from pathlib import Path
import tuning_driver as T
D=Path(__file__).resolve().parent
if __name__=='__main__':
 p=D/'load_tuning/frozen_selection.json'
 while not p.exists():time.sleep(10)
 f=json.loads(p.read_text());T.PLAN=f['plan'];T.OUT=D/'load_tuning'
 T.RUNS.update(json.loads((T.OUT/'runs_index.json').read_text()))
 jobs=[]
 for rec in f['selection']:
  ranked=[rec['candidate']]+rec['candidate_alternatives']
  for choice in ranked[:2]:
   for q in [0,1,4]:
    spec=dict(choice['spec'],queue_k=q,ready_queue_k=q)
    for seed in T.PLAN['seeds']:jobs.append((rec['cell'],spec,seed,256))
 T.save(T.OUT/'postqueue_refinement_plan.json',{'source_frozen_sha256':T.sha(p),'scope':'validation only; no test load runs started; top2 candidate parameter sets additionally vary post and ready queue together over 0,1,4; retain all originals','jobs':jobs})
 print('REFINE',len(jobs),flush=True);T.batch(jobs,'refine',16)
 for rec in f['selection']:
  ranked=T.summaries(rec['cell'],'candidate',256)
  rec['candidate']=ranked[0];rec['candidate_alternatives']=ranked[1:]
  rec['candidate_mean_opt_diagnostic']=min(ranked,key=lambda r:(bool(r['overloaded_seeds']),r['mean_seed_mean_response_us']))
 f['postqueue_refinement']=json.loads((T.OUT/'postqueue_refinement_plan.json').read_text());f['created_epoch']=time.time()
 T.save(T.OUT/'frozen_selection_refined.json',f);print('FROZEN REFINED',flush=True)

import socket
assert socket.gethostname().startswith(('cloudsys','kexin-server'))
import json,multiprocessing as mp,hashlib,os
from pathlib import Path
from candidate_twophase_experiment import R,load,load_scores,evaluate
D=None;P=None;S=None

def run(job):
 l,s,n=job;return l,s,n,evaluate(D[:n],'validation',l,s,P,S)
def save(p,v):
 t=Path(str(p)+'.tmp');t.write_text(json.dumps(v,indent=2));t.replace(p)
if __name__=='__main__':
 D=load('validation');S=load_scores('validation','pq8t');P=json.loads((R/'candidate_measured_provisional_profile.json').read_text());old=json.loads((R/'candidate_measured_finalists.json').read_text());jobs=[]
 for l,rr in old.items():
  for v in rr.values():
   for k in [1,4,8]:
    for n in [32,256]:jobs.append((l,dict(v['spec'],pre_queue_k=k),n))
 out={};dest=R/'candidate_prequeue_rows';dest.mkdir(exist_ok=True)
 print('START',os.getpid(),len(jobs),flush=True)
 with mp.get_context('fork').Pool(2) as pool:
  for i,(l,s,n,r) in enumerate(pool.imap_unordered(run,jobs),1):
   k=json.dumps(s,sort_keys=True);f=dest/(l+'_'+str(n)+'_'+hashlib.sha256(k.encode()).hexdigest()[:16]+'.json');save(f,r)
   out.setdefault(l,{}).setdefault(str(n),{})[k]={**{a:b for a,b in r.items() if a!='rows'},'rows_file':str(f)}
   save(R/'candidate_prequeue_validation.json',out);print(i,len(jobs),l,n,s['pre_queue_k'],r['summary']['time_us'],flush=True)
 best={l:min(rr['256'].values(),key=lambda x:x['summary']['time_us']) for l,rr in out.items()}
 save(R/'candidate_prequeue_provisional_selection.json',{'provisional':True,'native_gate_profile_pending':True,'confirmation_authorized':False,'selections':best,'policy_sha256':hashlib.sha256((R/'candidate_twophase_experiment.py').read_bytes()).hexdigest(),'simulator_sha256':hashlib.sha256((R/'twophase_scenario_simulator.py').read_bytes()).hexdigest()})
 print('DONE',json.dumps({l:{'spec':v['spec'],'us':v['summary']['time_us']} for l,v in best.items()}),flush=True)

"""Remote-only staged two-phase validation tuning; no test/confirmation loads."""
import socket
HOST=socket.gethostname();assert HOST.startswith(('cloudsys','kexin-server'))
import json,itertools,hashlib,multiprocessing as mp,os,copy
from pathlib import Path
from twophase_remote_experiment import R,load,evaluate,load_scores
PFX='candidate_twophase';DATA=None;PROFILE=None;SCORES=None

def key(s):return json.dumps(s,sort_keys=True)
def save(p,x):
 t=Path(str(p)+'.tmp');t.write_text(json.dumps(x,indent=2));t.replace(p)
def one(job):
 l,s,n=job;return l,key(s),evaluate(DATA[:n],'validation',l,s,PROFILE,SCORES)
def batch(jobs,out,label):
 with mp.get_context('fork').Pool(2) as pool:
  for i,(l,k,v) in enumerate(pool.imap_unordered(one,jobs),1):
   path=R/(PFX+'_rows')/(label+'_'+l+'_'+hashlib.sha256(k.encode()).hexdigest()[:16]+'.json');save(path,v)
   out.setdefault(l,{})[k]={**{a:b for a,b in v.items() if a!='rows'},'rows_file':str(path)}
   if i%8==0:save(R/f'{PFX}_{label}.json',out);print(label,i,len(jobs),flush=True)
 save(R/f'{PFX}_{label}.json',out)
if __name__=='__main__':
 src=R/'gpu_cost_profile_optimized_frozen.json';PROFILE=copy.deepcopy(json.loads(src.read_text()));mpf=PROFILE['models']['pq8t']
 for sk in ['score_select_us_perwave','cold_score_select_us_perwave']:
  if sk in mpf:
   k2=mpf.get(sk+'_by_k',{}).get('2',mpf[sk]);mpf[sk]=k2;mpf[sk+'_by_k']={'1':k2,'2':k2}
 DATA=load('validation');SCORES=load_scores('validation','pq8t');(R/(PFX+'_rows')).mkdir(exist_ok=True)
 save(R/f'{PFX}_provisional_profile.json',PROFILE)
 save(R/f'{PFX}_manifest.json',{'host':HOST,'pid':os.getpid(),'source_profile_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'policy_sha256':hashlib.sha256((R/'twophase_remote_experiment.py').read_bytes()).hexdigest(),'simulator_sha256':hashlib.sha256((R/'twophase_scenario_simulator.py').read_bytes()).hexdigest(),'cost_scope':'provisional full top2 score/select cost for both new_k1 and2; no rejected/less-selected discount; native gate cost pending','fresh_or_confirmation_opened':False,'workers':2,'selection':'stage1 pin0/window128 threshold/queue/newk; stage2 top2 pin/window; full256 top2 per layout'})
 screen={l:{} for l in ['gorder','porder']};jobs=[]
 for l in screen:
  for q,n,g in itertools.product([4,8],[1,2],[.9,1.,1.05,1.1,1.25,1.5]):
   s=dict(pool_mib=16,timing_kind='score_only',full_distance_cost=True,mode='hybrid',method='pq8t',combine_cached=False,two_phase=True,skip_ready_frontier=True,ready_queue_k=8,queue_k=q,new_k=n,gate=g,pin_fraction=0.,budget=128)
   jobs.append((l,s,32))
 print('START',os.getpid(),'stage1',len(jobs),flush=True);batch(jobs,screen,'screen')
 jobs=[]
 for l,rows in screen.items():
  for rec in sorted(rows.values(),key=lambda r:r['summary']['time_us'])[:2]:
   for pin,w in itertools.product([0.,.25,.5],[32,64,128]):
    s=dict(rec['spec'],pin_fraction=pin,budget=w)
    if key(s) not in rows:jobs.append((l,s,32))
 batch(jobs,screen,'screen')
 finals={l:{} for l in screen};jobs=[]
 for l,rows in screen.items():
  for rec in sorted(rows.values(),key=lambda r:r['summary']['time_us'])[:2]:jobs.append((l,rec['spec'],256))
 batch(jobs,finals,'finalists')
 ordinary=json.loads((R/'ordinary_expanded_frozen.json').read_text())['selections'];winners={l:min(v.values(),key=lambda r:r['summary']['time_us']) for l,v in finals.items()}
 out={'host':HOST,'provisional':True,'native_gate_profile_pending':True,'confirmation_authorized':False,'selections':winners,'comparison':{l:{'candidate_us':v['summary']['time_us'],'ordinary_us':ordinary[l]['summary']['time_us'],'improvement_percent':100*(ordinary[l]['summary']['time_us']-v['summary']['time_us'])/ordinary[l]['summary']['time_us']} for l,v in winners.items()}}
 save(R/f'{PFX}_provisional_selection.json',out);print('DONE',json.dumps(out['comparison']),flush=True)

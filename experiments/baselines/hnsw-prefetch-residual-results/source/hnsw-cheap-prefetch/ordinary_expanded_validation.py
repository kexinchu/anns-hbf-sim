"""Remote-only expanded ordinary baseline; validation only, never confirmation."""
import socket
HOST=socket.gethostname();assert HOST.startswith(('cloudsys','kexin-server'))
import json,itertools,hashlib,multiprocessing as mp,os,time
from pathlib import Path
from remote_experiment import R,load,evaluate
PFX='ordinary_expanded';DATA=None;PROFILE=None

def key(spec):
 d=dict(spec)
 if not d.get('idle',False):d.pop('idle',None)
 return json.dumps(d,sort_keys=True)
def save(p,x):
 t=Path(str(p)+'.tmp');t.write_text(json.dumps(x,indent=2));t.replace(p)
def one(job):
 layout,spec,n=job;return layout,key(spec),evaluate(DATA[:n],'validation',layout,spec,PROFILE)
def batch(jobs,out,label):
 with mp.get_context('fork').Pool(2) as pool:
  for i,(layout,k,v) in enumerate(pool.imap_unordered(one,jobs),1):
   path=R/(PFX+'_rows')/(label+'_'+layout+'_'+hashlib.sha256(k.encode()).hexdigest()[:16]+'.json')
   save(path,v);out.setdefault(layout,{})[k]={**{a:b for a,b in v.items() if a!='rows'},'rows_file':str(path)}
   if i%10==0:save(R/f'{PFX}_{label}.json',out);print(label,i,len(jobs),flush=True)
 save(R/f'{PFX}_{label}.json',out)
if __name__=='__main__':
 manifest=json.loads((R/'remote_run_manifest.json').read_text());pp=Path(manifest['profile']);PROFILE=json.loads(pp.read_text());DATA=load('validation')
 assert hashlib.sha256(pp.read_bytes()).hexdigest()==manifest['profile_sha256']
 assert hashlib.sha256((R/'remote_experiment.py').read_bytes()).hexdigest()==manifest['experiment_sha256']
 assert hashlib.sha256((R/'scenario_simulator.py').read_bytes()).hexdigest()==manifest['simulator_sha256']
 (R/(PFX+'_rows')).mkdir(exist_ok=True)
 prior={l:{} for l in ['gorder','porder']}
 for fn in ['remote_validation_screen.json','remote_validation_finalists.json']:
  for l,rows in json.loads((R/fn).read_text()).items():
   for rec in rows.values():
    s=rec['spec']
    if s['method']=='ordinary' and s['pool_mib']==16:prior[l][(key(s),int(rec['summary']['queries']))]=rec
 screen={l:{} for l in prior};jobs=[];reused=0
 for l in prior:
  for k,w,p,idle in itertools.product([1,2,4,8],[8,16,32,64,128],[0.,.25,.5,.75,.9],[False,True]):
   s=dict(pool_mib=16,timing_kind='score_only',full_distance_cost=True,mode='hybrid',method='ordinary',pin_fraction=p,queue_k=k,budget=w,new_k=1)
   if idle:s['idle']=True
   sk=key(s)
   if (sk,32) in prior[l]:screen[l][sk]=prior[l][(sk,32)];reused+=1
   else:jobs.append((l,s,32))
 save(R/f'{PFX}_manifest.json',{'host':HOST,'pid':os.getpid(),'profile':str(pp),'profile_sha256':manifest['profile_sha256'],'experiment_sha256':manifest['experiment_sha256'],'simulator_sha256':manifest['simulator_sha256'],'screen_queries':32,'final_queries':256,'screen_total':400,'screen_reused':reused,'new_screen_jobs':len(jobs),'workers':2,'fresh_opened':False,'idle_controller':'common idealized metadata scan; requires native sensitivity if selected','budget':'16 MiB per layout; code memory reclaimed into cache; directory and cache metadata charged'})
 print('START',os.getpid(),'reused',reused,'jobs',len(jobs),flush=True);batch(jobs,screen,'screen')
 original=json.loads((R/'remote_frozen_selection.json').read_text())['selections'];final={l:{} for l in prior};jobs=[]
 for l in prior:
  picks=[r['spec'] for r in sorted(screen[l].values(),key=lambda r:r['summary']['time_us'])[:2]]
  picks.append({k:v for k,v in original[l]['16']['ordinary'].items() if k not in ['ledger','cache_plan','validation_us']})
  seen=set()
  for s in picks:
   sk=key(s)
   if sk in seen:continue
   seen.add(sk)
   if (sk,256) in prior[l]:final[l][sk]=prior[l][(sk,256)]
   else:jobs.append((l,s,256))
 batch(jobs,final,'finalists')
 winners={l:min(v.values(),key=lambda r:r['summary']['time_us']) for l,v in final.items()}
 save(R/f'{PFX}_frozen.json',{'selection':'validation32 screen; top2 plus original winner on validation256','selections':winners,'fresh_opened':False,'host':HOST,'cost_scope':'same frozen profile; idle metadata control idealized'})
 print('DONE',json.dumps({l:{'spec':v['spec'],'us':v['summary']['time_us']} for l,v in winners.items()}),flush=True)

import socket
assert socket.gethostname().startswith(('cloudsys','kexin-server'))
import json,multiprocessing as mp,hashlib,os,sys,itertools
from pathlib import Path
from candidate_twophase_experiment import R,load,load_scores,evaluate
D=None;P=None;S=None

def run(job):
 l,s,n=job;return l,s,n,evaluate(D[:n],'validation',l,s,P,S)
def save(p,v):
 t=Path(str(p)+'.tmp');t.write_text(json.dumps(v,indent=2));t.replace(p)
def batch(jobs,out,label):
 dest=R/'candidate_wide_rows';dest.mkdir(exist_ok=True)
 with mp.get_context('fork').Pool(2) as pool:
  for i,(l,s,n,r) in enumerate(pool.imap_unordered(run,jobs),1):
   k=json.dumps(s,sort_keys=True);f=dest/(l+'_'+str(n)+'_'+hashlib.sha256(k.encode()).hexdigest()[:16]+'.json');save(f,r)
   out.setdefault(l,{})[k]={**{a:b for a,b in r.items() if a!='rows'},'rows_file':str(f)}
   if i%8==0:print(label,i,len(jobs),flush=True);save(R/f'candidate_wide_{label}.json',out)
 save(R/f'candidate_wide_{label}.json',out)
if __name__=='__main__':
 pp=Path(sys.argv[1]);P=json.loads(pp.read_text());cost=P['models']['pq8t']['score_select_us_perwave_by_k'];assert all(str(k) in cost for k in [4,8]),'explicit native K4/K8 costs required'
 D=load('validation');S=load_scores('validation','pq8t');out={};jobs=[]
 for l,k,p,b in itertools.product(['gorder','porder'],[4,8],[0.,.25,.5],[32,64,128]):
  s=dict(pool_mib=16,timing_kind='score_only',full_distance_cost=True,mode='standalone',method='pq8t',combine_cached=False,two_phase=False,skip_ready_frontier=True,ready_queue_k=8,queue_k=0,new_k=k,gate=1.,pin_fraction=p,budget=b)
  jobs.append((l,s,32))
 print('START',os.getpid(),len(jobs),flush=True);batch(jobs,out,'screen')
 jobs=[]
 for l,rr in out.items():
  for r in sorted(rr.values(),key=lambda r:r['summary']['time_us'])[:2]:jobs.append((l,r['spec'],256))
 final={};batch(jobs,final,'finalists')
 save(R/'candidate_wide_profile_record.json',{'profile':str(pp),'sha256':hashlib.sha256(pp.read_bytes()).hexdigest(),'host':socket.gethostname(),'confirmation_opened':False,'explicit_k_costs':cost})
 print('DONE',json.dumps({l:min(r['summary']['time_us'] for r in rr.values()) for l,rr in final.items()}),flush=True)

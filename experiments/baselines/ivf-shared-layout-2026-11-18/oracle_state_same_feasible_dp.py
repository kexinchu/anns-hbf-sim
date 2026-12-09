"""Hindsight empirical same-quality-set state value; not a learned controller."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import json,hashlib,socket,signal,resource,time
from pathlib import Path
import numpy as np
R=Path('/home/kexin/ivf-shared-layout-2026-11-18/resident6')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def solve(cost,hits):
 n=512;M=256;B=51;dp=np.full((M+1,B+1),np.inf);dp[0,0]=0;choice=np.full((n,M+1,B+1),255,dtype='u1')
 for q in range(n):
  new=np.full_like(dp,np.inf)
  for k in range(3):
   m=10-int(hits[q,k]);b=int(hits[q,k]<9);v=dp[:M+1-m,:B+1-b]+cost[q,k];dest=new[m:,b:];take=v<dest;dest[take]=v[take];cv=choice[q,m:,b:];cv[take]=k
  dp=new
 if not np.isfinite(dp).any():return None
 m,b=np.unravel_index(np.argmin(dp),dp.shape);value=float(dp[m,b]);out=np.empty(n,'i4')
 for q in range(n-1,-1,-1):
  k=int(choice[q,m,b]);assert k<3;out[q]=k;m-=10-int(hits[q,k]);b-=int(hits[q,k]<9)
 assert m==b==0 and abs(cost[np.arange(n),out].sum()-value)<1e-5
 return out

def main():
 assert socket.gethostname()=='kexin-server';resource.setrlimit(resource.RLIMIT_AS,(4*1024**3,)*2);signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError()));signal.alarm(120)
 p=R/'two_query_bank_test512_v1/complete.json';assert sha(p)=='fe1280428aa18638b44fac06ae93e89cc27f0360643fa42fe5439a58d2f65c2c';q=R/'strong_policy_test_audit_v1/complete.json';t=q.parent.with_name(q.parent.name+'_watchdog')/'terminal.json';a=load(q);terminal=load(t);assert a['complete'] and terminal['complete'] and terminal['returncode']==0 and terminal['complete_sha256']==sha(q)
 membership=R/'adaptive_policy_membership_v1/manifest.json';ids=load(membership)['test_ids'];assert len(ids)==512 and a['query_ids']==ids
 state=load(p);assert state['complete'];ks=[20000,50000,100000];quality={(v['qid'],v['R']):v['hits'] for v in a['rows']};cost={(v['qid'],v['action'],v['schedule']):v['target_from_own_gpu_start_us'] for v in state['rows']}
 h=np.array([[quality[qi,k] for k in ks] for qi in ids]);c=np.array([[cost[qi,'fixed_'+str(k),'idle'] for k in ks] for qi in ids]);b=np.array([[cost[qi,'fixed_'+str(k),'two_query_burst'] for k in ks] for qi in ids]);assert np.isfinite(c).all() and np.isfinite(b).all()
 bindings={str(x):sha(x) for x in [Path(__file__),p,q,t,membership]};D=R/'state_same_feasible_oracle_v1';assert not D.exists();D.mkdir();start=time.monotonic();x=solve(c,h);y=solve(b,h);result=dict(complete=True,input_sha256=bindings,feasible=x is not None,quality_constraints=dict(total_misses_max=256,bad_queries_max=51),query_units=512)
 if x is not None:
  assert y is not None;ix=np.arange(512)
  def describe(z):return dict(R_counts={str(k):int((z==j).sum()) for j,k in enumerate(ks)},mean_recall=float(h[ix,z].mean()/10),fraction_at_least09=float((h[ix,z]>=9).mean()),cold_mean_us=float(c[ix,z].mean()),burst_mean_us=float(b[ix,z].mean()))
  value=float((b[ix,x]-b[ix,y]).mean());bound=float(np.ptp(b-c,axis=1).mean());assert value>=-1e-8 and value<=bound+1e-8
  result.update(cold_optimized=describe(x),burst_optimized=describe(y),state_value_same_feasible_mean_us=value,cost_shift_range_mean_bound_us=bound)
  np.savez(D/'allocations.npz',query_ids=np.array(ids),cold_R=np.array(ks)[x],burst_R=np.array(ks)[y]);result['allocation_sha256']=sha(D/'allocations.npz')
 result.update(elapsed_seconds=time.monotonic()-start,scope='Exact finite-family empirical quality-constrained hindsight optimization; same512queries/threeR, static modelproducer matrix. Isolates changing allocation for modeled state, not prediction error, executable policy, population oracle or E2E.')
 assert all(sha(p)==s for p,s in bindings.items());(D/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()

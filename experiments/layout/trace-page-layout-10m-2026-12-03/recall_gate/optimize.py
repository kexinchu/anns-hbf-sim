import os,sys,json,time,ctypes as C,resource,hashlib
from pathlib import Path
import numpy as np
D=Path("/dev/shm/kec23008_recall_gate_20261203");P=Path("/home/kec23008/trace-page-layout-10m-2026-12-03");sys.path.insert(0,str(P));from runner import Engine
B=P/'budget_optimizer';T=time.monotonic();times={};N=10000000;NP=(N+2)//3;PAGECAP=65536
m=json.loads((P/'inputs.json').read_text());x=np.memmap(m['base'],'f4',mode='r',shape=(25000000,m['D']))[:N];g=np.memmap(m['graph'],'u4',mode='r',shape=(N,64));q=np.load(P/'train.npy',mmap_mode='r');assert len(q)==100000
engine=Engine(x,g);lib=C.CDLL(str(B/'engine_collect.so'));lib.collect.argtypes=engine.lib.search.argtypes+[C.c_void_p,C.c_uint,C.c_void_p,C.c_uint];lib.reverse_index.argtypes=[C.c_void_p,C.c_void_p,C.c_uint,C.c_void_p,C.c_void_p,C.c_uint]
z=np.load(P/'layout_train_paths.npz');perm=z['perm'].copy();inv=z['inv'].copy();layout=(perm,inv,3)
def collect(queries,propose=False,threads=4):
 queries=np.ascontiguousarray(queries,'f4');a=np.empty((len(queries),10),'u4');s=np.zeros((len(queries),6),'f8');pages=np.empty((len(queries),PAGECAP),'u4');props=np.full((len(queries),4,4),2**32-1,'u4') if propose else None
 lib.collect(x.ctypes.data,g.ctypes.data,N,m['D'],64,queries.ctypes.data,len(queries),perm.ctypes.data,inv.ctypes.data,3,80,16,1,a.ctypes.data,s.ctypes.data,None,0,threads,pages.ctypes.data,PAGECAP,None if props is None else props.ctypes.data,0 if props is None else 4)
 assert s[:,0].max()<=PAGECAP,'page log truncated'
 return a,s,pages,props

z=np.load(B/'base_stats.npz');baseans=z['answers'];basest=z['stats'];basepages=np.memmap(B/'base_pages.u32','u4',mode='r');qo=np.load(B/'base_query_offsets.npy');post=np.memmap(B/'base_inverted.u32','u4',mode='r');po=np.load(B/'base_page_offsets.npy');ranked=np.load(B/'ranked_candidates.npz');keys=ranked['keys'];supports=ranked['support']
contains=lambda arr,p: (lambda k:k<len(arr) and int(arr[k])==p)(int(np.searchsorted(arr,p)))
def swap(a,b):
 ia=int(inv[a]);ib=int(inv[b]);perm[ia],perm[ib]=perm[ib],perm[ia];inv[a],inv[b]=inv[b],inv[a]
def affected(p1,p2):
 s=set(map(int,np.union1d(post[int(po[p1]):int(po[p1+1])],post[int(po[p2]):int(po[p2+1])])) )
 for qi,pp in dirty.items():
  if contains(pp,p1) or contains(pp,p2):s.add(qi)
  else:s.discard(qi)
 return np.array(sorted(s),'u4')

from common_gt import ExactGT
gt=ExactGT(x,q,D)
for arm in ['old','reserved']:
 start=time.monotonic();z=np.load(P/'layout_train_paths.npz');perm=z['perm'].copy();inv=z['inv'].copy();currentans=baseans.copy();currentst=basest.copy();hit_delta=np.zeros(len(q),dtype='i8');dirty={};replayed=0;accepted=[];evaluated=0;union=set();accunion=set();logs=[];counter=0.;route=0.;quality_seconds=0.;gt0=gt.queries;used=set();stop='budget'
 # Both arms receive 50000 full query replays; no accepted-swap cap.
 for phase,limit in ([('old',50000)] if arm=='old' else [('reserved',35000),('old',50000)]):
  for rank,key in enumerate(keys[:10000]):
   if limit-replayed<64:break
   if time.monotonic()-start>1200:stop='wall_cap';break
   if rank in used:continue
   support=int(supports[rank])
   if phase=='reserved' and support<2:break
   a=int(key)//N;b=int(key)%N;p1=int(inv[a]//3);p2=int(inv[b]//3)
   if p1==p2:continue
   t=time.monotonic();ids=affected(p1,p2);route+=time.monotonic()-t
   eligible=(len(ids)>512 and support>=2) if phase=='reserved' else len(ids)<=512
   if not eligible:continue
   row=dict(phase=phase,rank=rank,a=a,b=b,support=support,affected=len(ids))
   if not len(ids) or replayed+len(ids)>limit:continue
   used.add(rank);union.update(map(int,ids));before=currentst[ids].copy();oldans=currentans[ids].copy();swap(a,b);t=time.monotonic();newans=[];newst=[];newpages=[]
   for lo in range(0,len(ids),128):
    aa,ss,pp,_=collect(q[ids[lo:lo+128]]);newans.append(aa);newst.append(ss);newpages.extend([pp[j,:int(ss[j,0])].copy() for j in range(len(aa))])
   newans=np.concatenate(newans);newst=np.concatenate(newst);secs=time.monotonic()-t;counter+=secs;replayed+=len(ids);evaluated+=1
   same=np.array_equal(oldans,newans);delta=newst.sum(0)-before.sum(0);budget=newst[:,0].sum()<=1.05*before[:,0].sum() and newst[:,2].sum()<=1.05*before[:,2].sum();gt_t=time.monotonic();dh,quality_changes=gt.delta(ids,oldans,newans);quality_seconds+=time.monotonic()-gt_t;quality_ok=bool(dh.sum()>=0 and np.all(hit_delta[ids]+dh>=-1));ok=bool(quality_ok and budget and delta[1]<0)
   row.update(quality_pass=quality_ok,delta_hits=int(dh.sum()),improved_queries=int((dh>0).sum()),worsened_queries=int((dh<0).sum()),quality_changes=quality_changes,accepted=ok,same_answers=bool(same),budget_pass=bool(budget),delta=delta.tolist(),seconds=secs,fewer_rounds=int((newst[:,1]<before[:,1]).sum()),more_rounds=int((newst[:,1]>before[:,1]).sum()))
   if ok:
    hit_delta[ids]+=dh;accepted.append(row);accunion.update(map(int,ids));currentans[ids]=newans;currentst[ids]=newst
    for qi,pp in zip(ids,newpages):
     base=basepages[int(qo[qi]):int(qo[qi+1])]
     if np.array_equal(pp,base):dirty.pop(int(qi),None)
     else:dirty[int(qi)]=pp
   else:swap(a,b)
   logs.append(row)
   with (D/f'{arm}_decisions.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
   print(arm,phase,evaluated,'replays',replayed,'accepted',len(accepted),flush=True)
  if stop=='wall_cap':break
 optsecs=time.monotonic()-start
 np.savez(D/f'layout_{arm}.npz',perm=perm,inv=inv);assert np.array_equal(inv[perm],np.arange(N,dtype='u4'))
 # Stream full audit: no second large page-log/index copy.
 t=time.monotonic()
 for lo in range(0,len(q),128):
  aa,ss,pp,_=collect(q[lo:lo+128]);assert np.array_equal(aa,currentans[lo:lo+len(aa)]) and np.array_equal(ss,currentst[lo:lo+len(aa)])
  for j in range(len(aa)):
   qi=lo+j;expected=dirty[qi] if qi in dirty else basepages[int(qo[qi]):int(qo[qi+1])];assert np.array_equal(pp[j,:int(ss[j,0])],expected)
 dh_all,changes_all=gt.delta(np.arange(len(q)),baseans,currentans);assert np.array_equal(dh_all,hit_delta);assert hit_delta.sum()>=0 and hit_delta.min()>=-1
 np.savez(D/f'train_{arm}.npz',answers=currentans,stats=currentst,delta_hits=hit_delta)
 delta=currentst-basest
 out=dict(training_delta_hits=int(hit_delta.sum()),training_mean_recall_delta=float(hit_delta.sum()/len(q)/10),training_recall_up=int((hit_delta>0).sum()),training_recall_down=int((hit_delta<0).sum()),training_quality_changes=changes_all,quality_check_seconds=quality_seconds,additional_exact_gt_queries=gt.queries-gt0,arm=arm,replay_budget=50000,replayed=replayed,unused=50000-replayed,stop=stop,evaluated=evaluated,accepted=len(accepted),affected_unique=len(union),accepted_affected_unique=len(accunion),changed_stats=int(np.any(delta!=0,axis=1).sum()),fewer_rounds=int((delta[:,1]<0).sum()),more_rounds=int((delta[:,1]>0).sum()),base_mean=basest.mean(0).tolist(),final_mean=currentst.mean(0).tolist(),optimization_seconds=optsecs,counterfactual_seconds=counter,routing_seconds=route,full_audit_seconds=time.monotonic()-t,total_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,full100k_audit_pass=True,decisions=logs)
 (D/f'{arm}_summary.json').write_text(json.dumps(out,indent=2))
 print('FINISHED',arm,json.dumps({k:v for k,v in out.items() if k!='decisions'}),flush=True)
(D/'optimization_summary.json').write_text(json.dumps({'complete':True,'seconds':time.monotonic()-T}))

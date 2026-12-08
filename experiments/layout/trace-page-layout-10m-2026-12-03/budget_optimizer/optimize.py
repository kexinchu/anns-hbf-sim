import os,sys,json,time,ctypes as C,resource,hashlib
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;P=D.parent;sys.path.insert(0,str(P));from runner import Engine
T=time.monotonic();times={};N=10000000;NP=(N+2)//3;PAGECAP=65536
m=json.loads((P/'inputs.json').read_text());x=np.memmap(m['base'],'f4',mode='r',shape=(25000000,m['D']))[:N];g=np.memmap(m['graph'],'u4',mode='r',shape=(N,64));q=np.load(P/'train.npy',mmap_mode='r');assert len(q)==100000
engine=Engine(x,g);lib=C.CDLL(str(D/'engine_collect.so'));lib.collect.argtypes=engine.lib.search.argtypes+[C.c_void_p,C.c_uint,C.c_void_p,C.c_uint];lib.reverse_index.argtypes=[C.c_void_p,C.c_void_p,C.c_uint,C.c_void_p,C.c_void_p,C.c_uint]
z=np.load(P/'layout_train_paths.npz');perm=z['perm'].copy();inv=z['inv'].copy();layout=(perm,inv,3)
def collect(queries,propose=False,threads=8):
 queries=np.ascontiguousarray(queries,'f4');a=np.empty((len(queries),10),'u4');s=np.zeros((len(queries),6),'f8');pages=np.empty((len(queries),PAGECAP),'u4');props=np.full((len(queries),4,4),2**32-1,'u4') if propose else None
 lib.collect(x.ctypes.data,g.ctypes.data,N,m['D'],64,queries.ctypes.data,len(queries),perm.ctypes.data,inv.ctypes.data,3,80,16,1,a.ctypes.data,s.ctypes.data,None,0,threads,pages.ctypes.data,PAGECAP,None if props is None else props.ctypes.data,0 if props is None else 4)
 assert s[:,0].max()<=PAGECAP,'page log truncated'
 return a,s,pages,props
def sweep(prefix,propose=False):
 t=time.monotonic();ans=np.empty((len(q),10),'u4');stats=np.zeros((len(q),6));offsets=np.zeros(len(q)+1,'u8');counts=np.zeros(NP,'u8');props=np.full((len(q),4,4),2**32-1,'u4') if propose else None
 with (D/(prefix+'_pages.u32')).open('wb') as f:
  for lo in range(0,len(q),256):
   a,s,pp,pr=collect(q[lo:lo+256],propose);hi=lo+len(a);ans[lo:hi]=a;stats[lo:hi]=s;ns=s[:,0].astype('u8');offsets[lo+1:hi+1]=offsets[lo]+np.cumsum(ns)
   flat=np.concatenate([pp[j,:int(c)] for j,c in enumerate(ns)]);f.write(flat.tobytes());counts+=np.bincount(flat,minlength=NP).astype('u8')
   if propose:props[lo:hi]=pr
   if lo%10240==0:print(prefix,hi,'seconds',time.monotonic()-t,flush=True)
 np.savez(D/(prefix+'_stats.npz'),answers=ans,stats=stats);np.save(D/(prefix+'_query_offsets.npy'),offsets)
 if propose:np.save(D/'proposals.npy',props)
 times[prefix+'_collection_seconds']=time.monotonic()-t;t=time.monotonic()
 po=np.r_[0,np.cumsum(counts)].astype('u8');pages=np.memmap(D/(prefix+'_pages.u32'),'u4',mode='r');out=np.memmap(D/(prefix+'_inverted.u32'),'u4',mode='w+',shape=(int(po[-1]),))
 lib.reverse_index(pages.ctypes.data,offsets.ctypes.data,len(q),po.ctypes.data,out.ctypes.data,NP);out.flush();np.save(D/(prefix+'_page_offsets.npy'),po);times[prefix+'_index_seconds']=time.monotonic()-t
 return ans,stats,pages,offsets,out,po,props
# Independent implementation equivalence before expensive collection.
rng=np.random.default_rng(20261209);checkids=np.sort(rng.choice(len(q),64,replace=False));a,s,_,_=collect(q[checkids],True);aa,ss,_,_=engine.run(q[checkids],layout,L=80,width=16,threads=8);assert np.array_equal(a,aa) and np.array_equal(s,ss)
baseans,basest,basepages,qo,post,po,props=sweep('base',True)
currentans=baseans.copy();currentst=basest.copy();dirty={};affected_union=set();accepted_union=set();changed_union=set();accepted=[];logs=[]
t=time.monotonic();pr=props.reshape(-1,4);valid=pr[:,0]<N;pr=pr[valid];keys=pr[:,0].astype('u8')*N+pr[:,1];uk,ix,ct=np.unique(keys,return_inverse=True,return_counts=True);gap=np.bincount(ix,weights=pr[:,2]);order=np.lexsort((uk,-gap,-ct));np.savez(D/'ranked_candidates.npz',keys=uk[order],support=ct[order],gap=gap[order]);times['proposal_ranking_seconds']=time.monotonic()-t
optstart=time.monotonic();evaluated=0;replayed=0;counter_secs=0.;routing_secs=0.;update_secs=0.;stop=None;max_dirty=0
contains=lambda arr,p: (lambda k:k<len(arr) and int(arr[k])==p)(int(np.searchsorted(arr,p)))
def current_pages(qid):
 return dirty[qid] if qid in dirty else basepages[int(qo[qid]):int(qo[qid+1])]
def affected(p1,p2):
 initial=np.union1d(post[int(po[p1]):int(po[p1+1])],post[int(po[p2]):int(po[p2+1])]);s=set(map(int,initial))
 for qi,pp in dirty.items():
  if contains(pp,p1) or contains(pp,p2):s.add(qi)
  else:s.discard(qi)
 return np.array(sorted(s),'u4')
def swap(a,b):
 ia=int(inv[a]);ib=int(inv[b]);perm[ia],perm[ib]=perm[ib],perm[ia];inv[a],inv[b]=inv[b],inv[a]
for rank,kidx in enumerate(order):
 if evaluated>=256:stop='evaluated_swap_cap';break
 if len(accepted)>=64:stop='accepted_swap_cap';break
 if replayed>=50000:stop='replay_query_cap';break
 if time.monotonic()-optstart>=1200:stop='optimization_wall_cap';break
 key=int(uk[kidx]);a=key//N;b=key%N;p1=int(inv[a]//3);p2=int(inv[b]//3)
 if p1==p2:continue
 t=time.monotonic();ids=affected(p1,p2);routing_secs+=time.monotonic()-t
 row=dict(rank=rank,a=a,b=b,pages=[p1,p2],support=int(ct[kidx]),affected=len(ids))
 if len(ids)>512 or replayed+len(ids)>50000:
  row['status']='unvalidated_affected_or_remaining_budget';logs.append(row);continue
 if len(ids)==0:row['status']='no_affected_query';logs.append(row);continue
 affected_union.update(map(int,ids));before=currentst[ids].copy();oldans=currentans[ids].copy();swap(a,b);t=time.monotonic();newans,newst,newpages,_=collect(q[ids],False);secs=time.monotonic()-t;counter_secs+=secs;evaluated+=1;replayed+=len(ids)
 same=bool(np.array_equal(oldans,newans));delta=newst.sum(0)-before.sum(0);budget=bool(newst[:,0].sum()<=1.05*before[:,0].sum() and newst[:,2].sum()<=1.05*before[:,2].sum());ok=same and budget and delta[1]<0
 row.update(status='accepted' if ok else 'rejected',same_answers=same,budget_pass=budget,delta_totals=delta.tolist(),seconds=secs,changed_stats_queries=int(np.any(newst!=before,axis=1).sum()))
 if ok:
  t=time.monotonic();accepted.append(row);accepted_union.update(map(int,ids));changed_union.update(int(ids[j]) for j in range(len(ids)) if np.any(newst[j]!=before[j]));currentans[ids]=newans;currentst[ids]=newst
  for j,qi in enumerate(ids):
   pp=newpages[j,:int(newst[j,0])].copy();base=basepages[int(qo[qi]):int(qo[qi+1])]
   if np.array_equal(pp,base):dirty.pop(int(qi),None)
   else:dirty[int(qi)]=pp
  max_dirty=max(max_dirty,len(dirty));update_secs+=time.monotonic()-t
 else:swap(a,b)
 logs.append(row)
 with (D/'optimization.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
 if evaluated%16==0:print('OPT',evaluated,'accepted',len(accepted),'replays',replayed,'dirty',len(dirty),flush=True)
else:stop='candidate_exhaustion'
times['optimization_seconds']=time.monotonic()-optstart;times.update(counterfactual_seconds=counter_secs,routing_seconds=routing_secs,update_seconds=update_secs)
np.savez(D/'layout_optimized.npz',perm=perm,inv=inv);assert np.array_equal(inv[perm],np.arange(N,dtype='u4'))
np.savez(D/'cached_training.npz',answers=currentans,stats=currentst)
# Full verification is a required independent audit, not a reward or further proposal pass.
fa,fs,fp,fqo,fi,fpo,_=sweep('final',False);assert np.array_equal(fa,currentans) and np.array_equal(fs,currentst),'incremental affected-set accounting failed';assert np.array_equal(fa,baseans)
for qi in range(len(q)):
 assert np.array_equal(current_pages(qi),fp[int(fqo[qi]):int(fqo[qi+1])]),('page accounting failed',qi)
# Check route sets against independently rebuilt final CSR.
for kidx in order[:128]:
 key=int(uk[kidx]);a=key//N;b=key%N;p1=int(inv[a]//3);p2=int(inv[b]//3);exact=np.union1d(fi[int(fpo[p1]):int(fpo[p1+1])],fi[int(fpo[p2]):int(fpo[p2+1])]);assert np.array_equal(exact,affected(p1,p2))
h=hashlib.sha256()
with open(m['graph'],'rb') as f:
 while b:=f.read(16<<20):h.update(b)
assert h.hexdigest()==m['graph_sha256']
np.save(D/'evaluated_affected_queries.npy',sorted(affected_union));np.save(D/'accepted_affected_queries.npy',sorted(accepted_union))
out=dict(budgets=dict(evaluated_swaps=256,accepted_swaps=64,replay_queries=50000,max_affected=512,optimization_seconds=1200),stop=stop,training_queries=len(q),candidate_occurrences=len(pr),unique_candidates=len(uk),evaluated_swaps=evaluated,accepted_swaps=len(accepted),replay_queries=replayed,evaluated_affected_unique=len(affected_union),accepted_affected_unique=len(accepted_union),actual_changed_training_queries=int(np.any(fs!=basest,axis=1).sum()),ever_changed_stats_queries=len(changed_union),dirty_query_peak=max_dirty,accepted=accepted,proposal_decisions=logs,times=times,total_seconds=time.monotonic()-T,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,base_mean=basest.mean(0).tolist(),final_mean=fs.mean(0).tolist(),base_incidences=int(qo[-1]),final_incidences=int(fqo[-1]),checks=dict(original_engine_exact_match=True,all100k_cached_answers_stats_and_pages_exact=True,all_training_ordered_answers_preserved=True,final_affected_CSR_128_candidates_exact=True,graph_hash_unchanged=True))
(D/'optimization_summary.json').write_text(json.dumps(out,indent=2));print('COMPLETE',json.dumps({k:v for k,v in out.items() if k not in ['accepted','proposal_decisions']}),flush=True)

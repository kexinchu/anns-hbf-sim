"""Independent causal policy runs. CPU functional reference, not GPU timing."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import json,time,collections,hashlib
from pathlib import Path
from functools import lru_cache
P=Path(__file__).resolve().parent
N=10_000_000; D=200; S=3
OLD=Path('/home/kec23008/hbf-blockgraph-2026-11-24')
QR=Path('/home/kec23008/trace-page-layout-10m-2026-12-03')
base=np.memmap('/dev/shm/hbf_gemm25m_base.f32',dtype='f4',mode='r',shape=(25_000_000,D))[:N]
graph=np.memmap(OLD/'graph.u32',dtype='u4',mode='r',shape=(N,64))
order=np.memmap(OLD/'order.u32',dtype='u4',mode='r',shape=(N,))
inv=np.memmap(OLD/'inverse.u32',dtype='u4',mode='r',shape=(N,))
assert np.array_equal(inv[order],np.arange(N,dtype='u4'))
def members(p):return np.asarray(order[p*S:min(N,p*S+S)],dtype='i8')
directory_build_ns=0
@lru_cache(maxsize=200000)
def directory(p):
 global directory_build_ns
 t=time.perf_counter_ns()
 v,c=np.unique(np.asarray(inv[np.asarray(graph[members(p)]).ravel()],dtype='i8')//S,return_counts=True)
 m=v!=p;v,c=v[m],c[m];ix=np.lexsort((v,-c))[:32]
 result=list(zip(map(int,v[ix]),map(int,c[ix])))
 directory_build_ns+=time.perf_counter_ns()-t
 return result
@lru_cache(maxsize=200000)
def center(p):
 global directory_build_ns
 t=time.perf_counter_ns();r=np.asarray(base[members(p)]).mean(axis=0)
 directory_build_ns+=time.perf_counter_ns()-t
 return r
def extras(demand,seen,k,rule,q):
 if not k:return []
 demand_set=set(demand)
 votes=collections.Counter();sources=collections.defaultdict(set)
 for p in demand:
  dr=directory(p);total=sum(c for _,c in dr)
  for rank,(r,c) in enumerate(dr):
   if r in seen or r in demand_set:continue
   votes[r]+= c if rule=='count' else c/total
   sources[r].add(p)
 ranked=sorted(votes,key=lambda r:(-votes[r],r))
 if rule=='centroid':
  shortlist=ranked[:256]
  return sorted(shortlist,key=lambda r:(-float(np.dot(center(r),q)),r))[:k]
 if rule!='diverse':return ranked[:k]
 # Greedy source coverage, downweight already represented source pages.
 candidates=ranked[:max(128,k*4)];covered=collections.Counter();out=[]
 for _ in range(min(k,len(candidates))):
  best=max(candidates,key=lambda r:(sum(1/(1+covered[s]) for s in sources[r]),votes[r],-r))
  candidates.remove(best);out.append(best)
  covered.update(sources[best])
 return out
def search(q,width,extra,rule,L=256):
 cand={};expanded=set();seen=set();rounds=[];cpu_total=0;all_scores={}
 def consume(pages,control_us,demand_count):
  vv=np.concatenate([members(p) for p in pages]);ss=np.einsum('ij,j->i',np.asarray(base[vv]),q,optimize=False)
  for v,s in zip(vv,ss):cand[int(v)]=float(s);all_scores[int(v)]=float(s)
  # This is the operation later benchmarked on GPU, excluded from CPU control.
  keep=sorted(cand,key=lambda v:(-cand[v],v))[:L]
  vals=[cand[v] for v in keep];cand.clear();cand.update(zip(keep,vals))
  seen.update(pages)
  rounds.append(dict(pages=pages,demand=demand_count,control_us=control_us))
 initial=sorted(set(int(inv[x])//S for x in [0,N//4,N//2,3*N//4]))
 consume(initial,0,len(initial))
 for step in range(2048):
  t=time.perf_counter_ns();oldbuild=directory_build_ns
  chosen=[v for v in cand if v not in expanded][:width]
  if not chosen:break
  assert all(int(inv[v])//S in seen for v in chosen)
  expanded.update(chosen)
  demand=sorted(set(map(int,np.asarray(inv[np.asarray(graph[chosen]).ravel()],dtype='i8')//S))-seen)
  # Directory contents are static graph metadata. Cache misses are offline construction.
  ex=extras(demand,seen,extra,rule,q) if demand else []
  pg=demand+ex
  control=(time.perf_counter_ns()-t-(directory_build_ns-oldbuild))/1000
  cpu_total+=control
  if pg:
   assert len(set(pg))==len(pg) and not (set(pg)&seen)
   consume(pg,control,len(demand))
  elif rounds:rounds[-1]['control_us']+=control
 else:raise RuntimeError('iteration limit')
 ids=list(cand)[:10]
 # Independently verify final top10 against all consumed values.
 assert ids==sorted(all_scores,key=lambda v:(-all_scores[v],v))[:10]
 return dict(ids=ids,rounds=rounds,page_count=len(seen),expanded=len(expanded),cpu_control_us=cpu_total)
queries=np.load(QR/'test.npy'); gt=np.load(QR/'gt.npz')['ids']
configs=[(w,0,'none') for w in [4,16,32,64,128]]+[(16,k,r) for r in ['count','normalized','diverse'] for k in [16,64]]+[(16,16,'centroid')]
(P/'protocol.json').write_text(json.dumps(dict(configs=configs,L=256,tune_query_indices=[32,48],validation_query_indices=[48,80],page_bytes=4096,records_per_page=3,query_batch=1,directory='top32 graph edge frequency; IDs+uint16 counts, ideal offline construction; CPU lookup/select measured',performance_kind='CPU functional trace, GPU/HBF timing composed separately'),indent=2))
existing=[json.loads(l) for l in (P/'traces.jsonl').read_text().splitlines()] if (P/'traces.jsonl').exists() else []
finished={(r['width'],r['extra'],r['rule'],r['query']) for r in existing}
with (P/'traces.jsonl').open('a') as f:
 for width,k,rule in configs:
  for qi in range(32,80):
   if (width,k,rule,qi) in finished:continue
   r=search(queries[qi],width,k,rule)
   r.update(query=qi,split='tune' if qi<48 else 'validation',width=width,extra=k,rule=rule,recall=len(set(r['ids'])&set(map(int,gt[512+qi,:10])))/10)
   f.write(json.dumps(r)+'\n');f.flush()
  print(width,k,rule,'done',flush=True)
(P/'search_done.json').write_text(json.dumps(dict(complete=True,queries=48,configs=len(configs),new_gpu_measurement=False,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))

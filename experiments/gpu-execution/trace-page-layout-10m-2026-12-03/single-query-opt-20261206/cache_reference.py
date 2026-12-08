"""Independent FP32 search: computed distance != discovered navigation candidate."""
import heapq, os, numpy as np

def search(x,g,q,perm,inv,L,width,mode):
 assert mode in ('A','Ac','B','C');n=len(x);cache={};discovered=set();expanded=set();loaded=set();best=[];front=[];waves=[];hits=0
 def fetch(parents,required):
  nonlocal hits
  required=sorted(set(required));fresh=[];computed=[];admitted=[]
  for v in required:
   p=int(inv[v])//3
   if p not in loaded:loaded.add(p);fresh.append(p)
  def compute(v):
   if v in cache:return
   assert int(inv[v])//3 in loaded
   acc=np.float32(0)
   for a,b in zip(x[v],q):acc=np.float32(acc+np.float32(a*b))
   cache[v]=float(acc);computed.append(v)
  if mode=='Ac':
   for p in sorted(fresh):
    for v in perm[p*3:min(n,p*3+3)]:compute(int(v))
  def admit(v):
   nonlocal hits
   if v in discovered:return
   if v in cache and v not in computed:hits+=1
   compute(v);discovered.add(v);admitted.append(v);pair=(-cache[v],v)
   if len(best)<L or pair<best[-1]:best.append(pair);best.sort();del best[L:];heapq.heappush(front,pair)
  for v in required:admit(v)
  if mode in ('B','C'):
   for p in sorted(fresh):
    for v in perm[p*3:min(n,p*3+3)]:admit(int(v))
  waves.append(dict(parents=list(parents),required=required,fresh=sorted(fresh) if mode in ('B','C') else fresh,computed=computed,admitted=admitted,scores=[cache[v] for v in computed]))
 fetch([],sorted({k*n//4 for k in range(4)}))
 while front:
  parents=[]
  while len(parents)<width and front:
   if len(best)==L and front[0]>best[-1]:front.clear();break
   _,v=heapq.heappop(front)
   if v not in expanded:expanded.add(v);parents.append(v)
  if not parents:break
  assert set(parents)<=discovered
  fetch(parents,[int(v) for p in parents for v in g[p] if int(v) not in discovered])
 answers=[v for _,v in best[:10]];answers += [2**32-1]*(10-len(answers))
 return dict(answers=answers,waves=waves,stats=[len(loaded),sum(bool(w['fresh']) for w in waves),len(cache),len(set(cache)-discovered),len(expanded),len(loaded)*4096],cache_hits=hits)

def validate_reference():
 import sys,json
 from pathlib import Path
 root=Path(__file__).resolve().parent;v1=Path(os.environ.get('V1_PATH',str(root.parent/'latency-v1')));sys.path.insert(0,str(v1));from trace_io import Exporter,read_trace
 out=root/'small';out.mkdir(exist_ok=True);rng=np.random.default_rng(20261204);cases=[];total_hits=0
 for seed in range(4):
  n=97+seed;d=8;g=rng.integers(0,n,(n,8),dtype='u4');g[:,0]=(np.arange(n)+1)%n;g[:,1]=g[:,0];x=rng.integers(-3,4,(n,d)).astype('f4');perm=rng.permutation(n).astype('u4');inv=np.empty(n,'u4');inv[perm]=np.arange(n,dtype='u4');e=Exporter(x,g)
  for j in range(3):
   q=rng.integers(-2,3,d).astype('f4')
   for width in [1,4,16]:
    L=24;baseline=search(x,g,q,perm,inv,L,width,'A');cached=search(x,g,q,perm,inv,L,width,'Ac');assert baseline['answers']==cached['answers'];total_hits+=cached['cache_hits']
    for a,b in zip(baseline['waves'],cached['waves']):
     for key in ['parents','required','fresh','admitted']:assert a[key]==b[key]
    assert len(baseline['waves'])==len(cached['waves'])
    for mode in ['A','B','C']:
     ref=baseline if mode=='A' else search(x,g,q,perm,inv,L,width,mode);path=out/'oracle.bin';aa,ss=e.run(q,(perm,inv,3),L,width,mode!='A',path);t=read_trace(path);assert list(aa)==ref['answers'];assert len(t['waves'])==len(ref['waves'])
     for a,b in zip(t['waves'],ref['waves']):
      for old,new in [('parents','parents'),('required','required'),('fresh','fresh'),('ids','admitted')]:assert list(a[old])==b[new]
    cases.append(dict(seed=seed,query=j,width=width,hits=cached['cache_hits']))
 # A cached-but-undiscovered best vector must NEVER appear in navigation.
 n=97;x=np.zeros((n,8),'f4');x[1]=100;g=np.zeros((n,8),'u4');q=np.ones(8,'f4');perm=inv=np.arange(n,dtype='u4')
 a=search(x,g,q,perm,inv,24,4,'A');c=search(x,g,q,perm,inv,24,4,'Ac');b=search(x,g,q,perm,inv,24,4,'B');assert a['answers']==c['answers'] and 1 not in c['answers'] and b['answers'][0]==1;assert 1 in c['waves'][0]['computed'] and 1 not in c['waves'][0]['admitted'];assert total_hits>0
 result=dict(pass_=True,paired_cases=len(cases),cached_later_demands=total_hits,undiscovered_best_node_excluded=True,oracle='original C++ scalarFP32 trace engine',cases=cases);(out/'reference_validation.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='cases'}))
if __name__=='__main__':validate_reference()

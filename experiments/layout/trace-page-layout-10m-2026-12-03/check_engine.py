"""Small correctness fixtures only; not a dataset/performance experiment."""
import heapq,json
import numpy as np
from runner import Engine,P

def reference(x,g,q,layout,L,width,extra):
 perm,inv,cap=layout;n=len(x);seen=set();expanded=set();loaded=set();front=[];best=[]
 counts=[0,0,0,0,0,0]
 def score(v,isextra):
  if v in seen:return
  seen.add(v);counts[2]+=1;counts[3]+=isextra
  # Integer-valued fixture makes accumulation order immaterial.
  p=(-float(sum(float(a)*float(b) for a,b in zip(x[v],q))),v)
  if len(best)<L or p<best[-1]:
   best.append(p);best.sort();del best[L:];heapq.heappush(front,p)
 def fetch(required):
  required=sorted(set(required));fresh=[]
  for v in required:
   page=int(inv[v])//cap
   if page not in loaded:loaded.add(page);fresh.append(page)
  counts[1]+=bool(fresh)
  for v in required:score(v,False)
  if extra:
   for p in sorted(fresh):
    for j in range(p*cap,min(n,(p+1)*cap)):score(int(perm[j]),True)
 fetch([k*n//4 for k in range(4)])
 while front:
  parents=[]
  while len(parents)<width and front:
   if len(best)==L and front[0]>best[-1]:front.clear();break
   _,v=heapq.heappop(front)
   if v in expanded:continue
   expanded.add(v);parents.append(v);counts[4]+=1
  if not parents:break
  fetch([int(w) for v in parents for w in g[v] if w<n and w not in seen])
 counts[0]=len(loaded);counts[5]=len(loaded)*4096
 return np.array([v for _,v in best[:10]],'u4'),np.array(counts)

rng=np.random.default_rng(73);n=53;d=7;degree=6
x=rng.integers(-8,9,(n,d)).astype('f4');q=rng.integers(-8,9,(8,d)).astype('f4')
g=rng.integers(0,n,(n,degree),dtype='u4');e=Engine(x,g)
layouts=[]
for cap in (1,3,7):
 p,i=e.pack(cap);layouts.append((p,i,cap))
 p=rng.permutation(n).astype('u4');i=np.argsort(p).astype('u4');layouts.append((p,i,cap))
cases=0
for layout in layouts:
 for L in (10,20):
  for width in (1,4):
   for extra in (False,True):
    a,s,_,_=e.run(q,layout,L,width,extra,threads=1)
    for j in range(len(q)):
     ra,rs=reference(x,g,q[j],layout,L,width,extra)
     assert np.array_equal(a[j],ra),(layout[2],L,width,extra,j)
     assert np.array_equal(s[j],rs)
     cases+=1
# All vertices scored at high L on a connected ring => independent exhaustive oracle.
g2=np.array([[(i+1)%n,(i-1)%n] for i in range(n)],'u4');e2=Engine(x,g2)
p=np.arange(n,dtype='u4');a,_,_,_=e2.run(q,(p,p,3),L=n,threads=1)
exact=np.array([np.lexsort((np.arange(n),-(x@v)))[:10] for v in q],'u4')
assert np.array_equal(a,exact)
result=dict(pass_=True,independent_reference_cases=cases,exhaustive_ring_queries=len(q),scope='small integer fixtures, no10M run or performance evidence')
(P/'correctness.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))

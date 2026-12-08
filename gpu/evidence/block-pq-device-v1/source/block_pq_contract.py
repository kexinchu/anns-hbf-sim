import pathlib,sys,numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'gpu'))
from block_pq import PQ,search
from block_search_packed import Store,layout
rng=np.random.default_rng(79);cent=rng.integers(0,16,(16,256,8)).astype('float32');codes=rng.integers(0,256,(64,16),dtype='uint8');q=rng.integers(0,16,128).astype('float32');pq=PQ(codes,cent);pq.begin(q)
a=pq.score(list(range(64)))
for i in range(64):
 ref=256*sum((int(cent[m,int(codes[i,m]),j])-int(q[m*8+j]))**2 for m in range(16) for j in range(8));assert a[i]==ref
x=rng.integers(0,16,(64,128)).astype('float32');g=np.array([[(i+k)%64 for k in range(1,33)] for i in range(64)],dtype='uint32');o=layout(g)
truth=sorted(range(64),key=lambda i:(sum((int(v)-int(w))**2 for v,w in zip(x[i],q)),i))[:10]
for k in [0,1,2,5]:
 s=Store(x,g,o);r=search(s,pq,q,64,k,True);assert r['answer']==truth and r['rounds']==64
 expanded=set()
 for front,_,_ in r['trace']:
  assert not expanded.intersection(front) and len(front)<=k+1
  if k:
   target=front[0];p=int(s.inv[target])//6;others=[int(v) for v in o[p*6:(p+1)*6] if int(v) not in expanded and int(v)!=target]
   nearest=sorted(others,key=lambda i:(sum((int(v)-int(w))**2 for v,w in zip(x[i],q)),i))[:k];assert front[1:]==nearest
  expanded.update(front)
 assert r['hbf_bytes']==4096*r['hbf_pages']
for bad in [-1,3,6]:
 try:search(Store(x,g,o),pq,q,64,bad)
 except AssertionError:pass
 else:raise AssertionError('illegal pruning accepted')
try:PQ(codes[:,:8],cent)
except AssertionError:pass
else:raise AssertionError('illegal code dimensions accepted')
print('PASS 64 independent scalar ADCs; 4 exact/pruning oracles; 4 negatives')

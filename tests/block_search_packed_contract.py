import pathlib,sys,numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'gpu'))
from block_search_packed import Store,search,layout
rng=np.random.default_rng(20)
for seed in range(20):
 n=64;x=rng.integers(0,20,(n,128)).astype('float32');q=rng.integers(0,20,128).astype('float32')
 g=np.array([[(i+k)%n for k in range(1,33)] for i in range(n)],dtype='uint32');o=layout(g)
 a=search(Store(x,g,np.arange(n)),q,64,False,True);b=search(Store(x,g,o),q,64,False,True)
 assert a['answer']==b['answer'] and a['trace']==b['trace']
 c=search(Store(x,g,o),q,64,True,True)
 # Independent full enumeration with Python scalar arithmetic.
 truth=sorted(range(n),key=lambda i:(sum((int(v)-int(w))**2 for v,w in zip(x[i],q)),i))[:10]
 assert a['answer']==c['answer']==truth
 assert c['rounds']==n and sum(len(t[0]) for t in c['trace'])==n
s=Store(x,g,o);s.reset()
for p in range(10):s.page('vec',p)
assert len(s.cache)==8
try:Store(x,g,np.zeros(n,dtype='int32'))
except AssertionError:pass
else:raise AssertionError('invalid permutation accepted')
try:search(s,q,1,False)
except AssertionError:pass
else:raise AssertionError('invalid beam accepted')
print('PASS 20 scalar-oracle/layout differential cases, LRU bound, 2 negatives')

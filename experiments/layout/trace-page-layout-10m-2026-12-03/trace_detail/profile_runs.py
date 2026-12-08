import sys,json,ctypes as C
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;P=D.parent;sys.path.insert(0,str(P));from runner import Engine
m=json.loads((P/'inputs.json').read_text());n=m['N'];d=m['D'];x=np.memmap(m['base'],'f4',mode='r',shape=(25000000,d))[:n];g=np.memmap(m['graph'],'u4',mode='r',shape=(n,64));e=Engine(x,g)
lib=C.CDLL(str(D/'engine_profile.so'));lib.profile.argtypes=e.lib.search.argtypes
ids=np.sort(np.random.default_rng(20261206).choice(4096,1024,replace=False));q=np.ascontiguousarray(np.load(P/'followup/queries.npy')[4096:][ids]);gt=np.load(P/'followup/gt.npz')['ids'][4096:][ids];rows=[]
for w in [4,16]:
 for name in ['graph_bnp','train_paths']:
  z=np.load(P/f'layout_{name}.npz');p=z['perm'];i=z['inv'];a=np.empty((len(q),10),'u4');s=np.zeros((len(q),11),'f8')
  lib.profile(x.ctypes.data,g.ctypes.data,n,d,64,q.ctypes.data,len(q),p.ctypes.data,i.ctypes.data,3,80,w,1,a.ctypes.data,s.ctypes.data,None,0,2)
  saved=np.load(P/'followup'/f'test_{name}{"_w16" if w==16 else ""}_L80.npz');assert np.array_equal(a,saved['answers'][ids]);assert np.array_equal(s[:,:6],saved['stats'][ids])
  np.savez(D/f'profile_{name}_w{w}.npz',ids=ids,stats=s)
  rows.append(dict(layout=name,width=w,L=80,mean=s.mean(0).tolist(),extra_expanded_fraction=float(s[:,7].sum()/s[:,3].sum()),extra_expansion_lag_mean=float(s[:,8].sum()/s[:,7].sum()),recall=float(np.mean([len(set(x)&set(y))/10 for x,y in zip(a,gt)]))))
  print(rows[-1],flush=True)
(D/'profile.json').write_text(json.dumps(dict(queries=1024,seed=20261206,columns=['pages','rounds','scored','extra_scored','expanded','cache_bytes','extra_admitted','extra_expanded','extra_expansion_lag_sum','extra_finaltop10','extra_finaltopL'],rows=rows,exact_archive_match=True),indent=2))

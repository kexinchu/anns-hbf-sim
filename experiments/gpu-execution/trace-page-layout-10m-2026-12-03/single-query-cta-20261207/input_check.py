import json,hashlib
from pathlib import Path
import numpy as np
from trace_io import read_trace
P=Path(__file__).resolve().parent;R=Path('/home/kec23008/trace-page-layout-10m-2026-12-03');V=Path('/dev/shm/trace-page-layout-latency-v2-20261204');m=json.loads((R/'inputs.json').read_text());X=np.memmap(m['base'],'f4',mode='r',shape=(25000000,200));G=np.memmap(m['graph'],'u4',mode='r',shape=(10000000,64));qs=np.load(R/'followup/queries.npy');f=json.loads((V/'data/frozen.json').read_text());out=[]
for method in ['A','Ac','B','C']:
 for qi in range(2):
  t=read_trace(V/'data/test'/f'{method}_w16'/f'{qi:04}.bin');q=qs[4096+f['test_qids'][qi]];seen=set();h=hashlib.sha256(q.tobytes());n=0
  for ep,w in enumerate(t['waves']):
   vs=X[w['ids']];v=np.zeros(len(vs),'f4')
   for d in range(200):v+=vs[:,d]*q[d]
   assert np.array_equal(v.view('u4'),w['scores'].view('u4')),(method,qi,ep,'base/query changed')
   if ep==0:req=list(range(0,t['n'],t['n']//4))
   else:
    ng=G[w['parents']];h.update(ng.tobytes());req=sorted({int(x) for x in ng.ravel() if x<t['n'] and int(x) not in seen})
   assert req==list(w['required']),(method,qi,ep,'graph changed');seen.update(map(int,w['nav']));h.update(w['ids'].tobytes());h.update(vs.tobytes());n+=len(v)
  out.append(dict(method=method,query=qi,scores=n,visited_input_sha256=h.hexdigest(),pass_=True))
(P/'INPUT_GATE.json').write_text(json.dumps(dict(pass_=True,cases=out),indent=2));print('INPUT PASS',len(out))

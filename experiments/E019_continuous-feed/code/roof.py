"""Counterfactual: every address is visible at t=0, with an immediately recycled slot."""
from pathlib import Path
import sys,json,subprocess,ctypes,csv
import numpy as np
E=Path(__file__).resolve().parents[1]
out=Path(sys.argv[1])
groups=json.loads((E/'results'/sys.argv[2]/'raw/summary.json').read_text())['groups']
so=out/'roof.so'
subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared',str(E/'code/order.cpp'),'-o',str(so)],check=True)
sim=ctypes.CDLL(str(so.resolve())).isolated
sim.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p]
sim.restype=ctypes.c_int64
with (out/'roof.csv').open('x') as f:
    for B,run in [(48,'edge-001'),(64,'gpu-001')]:
        source=E.parent/'E016_batch-flow/results'/run/'raw'
        d=np.load(source/'trace.npz')['data'].astype('i8')
        pool=np.memmap(source/'pages.i32','i4','r')
        total=0;duration=0
        for rep in (0,1):
            ids=[r['i'] for r in groups[str(B)]['batches'] if r['rep']==rep]
            pages=np.concatenate([pool[d[i,20]:d[i,20]+d[i,13]] for i in ids])
            order=np.empty_like(pages)
            t=sim(len(pages),pages.ctypes.data,order.ctypes.data)
            assert order.min()==0 and order.max()==len(pages)-1 and np.bincount(order).max()==1
            ms=t/3e9
            r=dict(b=B,rep=rep,pages=len(pages),distinct=int(d[ids,21].sum()),ticks=t,
                ms=ms,wire_gbs=len(pages)*4096/ms/1e6,useful_gbs=d[ids,21].sum()*1024/ms/1e6)
            if B==48 and not rep:
                writer=csv.DictWriter(f,fieldnames=r.keys());writer.writeheader()
            writer.writerow(r)
            total+=len(pages);duration+=ms
        print(B,'all addresses ready, real page order',total*4096/duration/1e6,'GB/s',flush=True)

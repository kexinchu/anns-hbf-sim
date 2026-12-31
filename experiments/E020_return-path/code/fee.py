"""Post-hoc sensitivity to unhidden per-response dispatch, same SM sharing and W2."""
from pathlib import Path
import sys,json,csv,ctypes,subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np
E=Path(__file__).resolve().parents[1]
out=Path(sys.argv[1])
ref,main=[E/'results'/k/'raw' for k in sys.argv[2:4]]
src=E.parent/'E016_batch-flow/results/gpu-001/raw'
pages=np.memmap(src/'pages.i32','<i4','r')
t=json.loads((ref/'summary.json').read_text())
so=out/'fee.so'
subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared',str(E/'code/direct.cpp'),'-o',str(so)],check=True)
sim=ctypes.CDLL(str(so.resolve())).direct
sim.argtypes=[ctypes.c_int]*4+[ctypes.c_void_p]*7
sim.restype=ctypes.c_int
matrix=list(csv.DictReader((main/'grid.csv').open()))
chosen={k:max((v for v in matrix if v['path']==k and v['status']=='ok'),key=lambda v:float(v['qps'])) for k in ['direct','engine']}
data=[]
for rep in range(2):
    rows=[r for r in t['batches'] if r['rep']==rep]
    def collect(k,tp):
        return np.concatenate([np.fromfile(ref/f"{r['i']}.{k}",tp) for r in rows])
    data.append((collect('pairs.i32','<i4'),np.bitwise_count(collect('mask.u8','u1'))))
with np.load(main/'timeline.npz') as z:
    orig={k:[z[v['key']+s] for s in ['_inputs','','_stat']] for k,v in chosen.items()}
def point(job):
    path,fee=job
    m,base,stats=orig[path]
    assert (float(chosen[path]['sm_fraction']),int(chosen[path]['fifo_mib']))==((.5 if path=='direct' else 0.),64)
    a=np.zeros_like(base);s=np.zeros_like(stats)
    for r,(pairs,lanes) in enumerate(data):
        u=m[16*r:16*r+16];v=a[16*r:16*r+16]
        assert sim(16,65536,0,fee,u.ctypes.data,None,pages.ctypes.data,pairs.ctypes.data,
                   lanes.ctypes.data,v.ctypes.data,s[r].ctypes.data)==16
        assert np.array_equal(v[:,12:14],u[:,1:3]) and s[r,6]<=65536 and s[r,7]<=20000
        assert abs(s[r,9]*3e9-1024*lanes.sum())<.01
        assert np.all(v[:,7]-v[:,5]+1e-8>=v[:,11]+v[:,12]*fee/1e9)
    if not fee:assert np.array_equal(a,base) and np.array_equal(s,stats)
    ms=s[:,0].sum();lat=np.repeat(a[:,9]-a[:,1],64)
    assert ms>=a[:,11].sum()+t['totals']['n']*fee/1e9
    qps=2048000/ms
    assert qps<=float(chosen[path]['qps'])+.001
    row=dict(path=path,fee_ps=fee,added_us_batch=t['totals']['n']*fee/32e6,
             qps=qps,mean_ms=lat.mean(),p99_ms=np.percentile(lat,99),
             useful_gbs=t['totals']['distinct']*1024/ms/1e6,
             status='ok' if lat.mean()<=10 else 'mean',avg_qd=s[:,5].sum()/ms)
    return row,a,s
jobs=[(k,v) for v in (0,25,50,100,250,500,1000,2000) for k in chosen]
traces={}
with (out/'fees.csv').open('x') as f,ThreadPoolExecutor(2) as ex:
    for j,(r,a,s) in enumerate(ex.map(point,jobs)):
        if not j:w=csv.DictWriter(f,fieldnames=r);w.writeheader()
        w.writerow(r);f.flush()
        key=r['path']+str(r['fee_ps'])
        traces[key]=a;traces[key+'_stat']=s
        print(j+1,key,round(r['qps']),round(r['mean_ms'],3),round(r['useful_gbs'],2),flush=True)
np.savez_compressed(out/'timeline.npz',**traces)

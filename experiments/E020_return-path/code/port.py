"""Isolate a finite scoring port. Tiny sentinel front and return are *not* a GPU model."""
from pathlib import Path
import sys,json,csv,ctypes,subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np
E=Path(__file__).resolve().parents[1]
out=Path(sys.argv[1])
ref=E/'results'/sys.argv[2]/'raw'
t=json.loads((ref/'summary.json').read_text())
src=E.parent/'E016_batch-flow/results/gpu-001/raw'
d=np.load(src/'trace.npz')['data']
pages=np.memmap(src/'pages.i32','<i4','r')
so=out/'port.so'
subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared',str(E/'code/direct.cpp'),'-o',str(so)],check=True)
sim=ctypes.CDLL(str(so.resolve())).direct
sim.argtypes=[ctypes.c_int]*4+[ctypes.c_void_p]*7
sim.restype=ctypes.c_int
data=[]
for pass_id in range(2):
    rows=[r for r in t['batches'] if r['rep']==pass_id]
    def collect(k,tp):
        return np.concatenate([np.fromfile(ref/f"{b['i']}.{k}",tp) for b in rows])
    pairs=collect('pairs.i32','i4')
    widths=np.bitwise_count(collect('mask.u8','u1'))
    data.append((rows,pairs,widths,np.full_like(widths,4)))
def point(job):
    rate,mb,full=job
    run=[]
    for rows,pairs,widths,four in data:
        m=np.array([[r['i'],r['n'],r['pairs'],d[r['i'],20],1/3e9,1/3e9,r['pairs']/rate/1e6,0,0,0] for r in rows],'f8')
        assert len(m)==16
        a=np.zeros((len(m),16));s=np.zeros(10)
        size=four if full else widths
        assert sim(len(m),mb*1024,0,0,m.ctypes.data,None,pages.ctypes.data,pairs.ctypes.data,
                   size.ctypes.data,a.ctypes.data,s.ctypes.data)==16
        assert np.array_equal(a[:,12:14],m[:,1:3]) and s[6]<=mb*1024 and s[7]<=20000
        assert abs(s[9]*3e9-1024*size.sum())<.01
        assert abs(a[:,11].sum()-pairs.sum()/rate/1e6)<1.e-6
        run.append(s)
    st=np.array(run);s=st.sum(0);ms=s[0]
    r=dict(payload='full' if full else 'selected',rate_Gpairs=rate,fifo_mib=mb,ms=ms,
           useful_gbs=t['totals']['distinct']*1024/ms/1e6,wire_gbs=s[9]*3000/ms,avg_qd=s[5]/ms,
           max_qd=st[:,7].max(),blocked_pct=s[2]*100/ms,peak_fifo_mib=st[:,6].max()/1024)
    return r,st
jobs=[(v,m,0) for v in [1.05,1.2,2.] for m in (16,20,24,28,32,40,64)]
jobs+=[(1.2,m,1) for m in (32,40,48,64)]
stats=[]
with (out/'port.csv').open('x') as f,ThreadPoolExecutor(2) as ex:
    for i,(r,st) in enumerate(ex.map(point,jobs)):
        if not i:w=csv.DictWriter(f,fieldnames=r);w.writeheader()
        w.writerow(r);f.flush();stats.append(st)
        print(i+1,r['payload'],r['rate_Gpairs'],r['fifo_mib'],round(r['useful_gbs'],2),flush=True)
np.save(out/'stats.npy',stats)

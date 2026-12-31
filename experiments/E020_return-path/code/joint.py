"""Joint readout, contiguous-span and residual dispatch stress. No free GPU work."""
from pathlib import Path
import csv,ctypes,json,subprocess,sys
import numpy as np
from concurrent.futures import ThreadPoolExecutor
E=Path(__file__).resolve().parents[1]
out=Path(sys.argv[1])
ref,primary,detail=[E/'results'/k/'raw' for k in sys.argv[2:5]]
t=json.loads((ref/'summary.json').read_text())
pages=np.memmap(E.parent/'E016_batch-flow/results/gpu-001/raw/pages.i32','<i4','r')
so=out/'joint.so'
subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared',str(E/'code/direct.cpp'),'-o',str(so)],check=True)
sim=ctypes.CDLL(str(so.resolve())).direct
sim.argtypes=[ctypes.c_int]*4+[ctypes.c_void_p]*7
sim.restype=ctypes.c_int
bills={}
for root in (primary,detail):
    rows={x['key']:x for x in csv.DictReader((root/'grid.csv').open())}
    with np.load(root/'timeline.npz') as z:
        for k in rows:
            if k in {'direct_fine_64_0.515152_0_1','direct_faster_64_0.4375_0_1.5',
                      'engine_rate_64_0_0_0.6','engine_rate_64_0_0_0.7','engine_extra_hw_64_0_0_1'}:
                bills[k]=(rows[k],z[k+'_inputs'],z[k],z[k+'_stat'])
assert len(bills)==5
span=np.array([0]+[j.bit_length()-(j&-j).bit_length()+1 for j in range(1,16)],'u1')
data=[]
for rep in range(2):
    rows=[r for r in t['batches'] if r['rep']==rep]
    def collect(k,tp):
        return np.concatenate([np.fromfile(ref/f"{r['i']}.{k}",tp) for r in rows])
    mask=collect('mask.u8','u1')
    data.append((collect('pairs.i32','<i4'),np.bitwise_count(mask),span[mask]))
def point(job):
    key,size=job
    old,m,base,stats=bills[key]
    stress=bool(size)
    mb=size or 64
    rd,fee=(2,250) if stress else (0,0)
    a=np.zeros_like(base);s=np.zeros_like(stats)
    for rep,(pairs,sel,contiguous) in enumerate(data):
        lanes=contiguous if stress else sel
        u=m[16*rep:16*rep+16];v=a[16*rep:16*rep+16]
        assert sim(16,mb*1024,rd,fee,u.ctypes.data,None,pages.ctypes.data,pairs.ctypes.data,
                   lanes.ctypes.data,v.ctypes.data,s[rep].ctypes.data)==16
        assert np.array_equal(v[:,12:14],u[:,1:3]) and s[rep,6]<=mb*1024 and s[rep,7]<=20000
        assert abs(s[rep,9]*3e9-1024*lanes.sum())<.01
        assert np.all(v[:,7]-v[:,5]+1e-8>=v[:,11]+v[:,12]*fee/1e9)
        assert np.array_equal(v[:,1],np.r_[0.,0.,np.sort(v[:,9])[:-2]])
    if not stress:assert np.array_equal(a,base) and np.array_equal(s,stats)
    ms=s[:,0].sum();lat=np.repeat(a[:,9]-a[:,1],64)
    assert ms>=a[:,11].sum()+t['totals']['n']*fee/1e9
    qps=2048000/ms
    assert qps<=float(old['qps'])+.001
    row=dict(key=key,path=old['path'],sm_fraction=old['sm_fraction'],score_speed=old['score_speed'],
             wire='span' if stress else 'mask',readout_us=rd,fee_ps=fee,fifo_mib=mb,
             vram_gib=float(old['vram_gib'])+(mb-64)/1024,recall=old['recall'],
             qps=qps,qps0=1024000/s[0,0],qps1=1024000/s[1,0],mean_ms=lat.mean(),p99_ms=np.percentile(lat,99),
             wire_gbs=s[:,9].sum()*3000/ms,useful_gbs=t['totals']['distinct']*1024/ms/1e6,
             status='ok' if lat.mean()<=10 else 'mean',avg_qd=s[:,5].sum()/ms)
    return row,a,s
jobs=[(k,v) for v in (0,32,48,64) for k in bills]
traces={}
with (out/'joint.csv').open('x') as f,ThreadPoolExecutor(2) as ex:
    for j,(r,a,s) in enumerate(ex.map(point,jobs)):
        if not j:w=csv.DictWriter(f,fieldnames=r);w.writeheader()
        w.writerow(r);f.flush()
        key=r['key']+'_'+str(jobs[j][1])
        traces[key]=a;traces[key+'_stat']=s
        print(j+1,key,round(r['qps']),round(r['mean_ms'],3),round(r['useful_gbs'],2),flush=True)
np.savez_compressed(out/'timeline.npz',**traces)

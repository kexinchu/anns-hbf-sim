"""Replay archived GPU boundaries over the independent E020 heap clock."""
from fixed import *
import ctypes as ct
import subprocess,tempfile,os
HZ=3000000000
def tick(v):
    return np.rint(np.asarray(v)*HZ).astype(np.int64)
def eqt(a,b,u=1):
    delta=np.max(np.abs(tick(a)-tick(b)))
    assert delta<=u,(delta,u)
@lru_cache(maxsize=1)
def inspect_fn():
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        so=Path(tmp)/'reference.so'
        subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared',str(HERE/'clock.cpp'),'-o',str(so)],
            check=True,env=dict(os.environ,TMPDIR=tmp))
        lib=ct.CDLL(str(so))
    fn=lib.inspect
    fn.argtypes=[ct.c_int]*4+[ct.c_void_p]*4+[ct.c_int]+[ct.c_void_p]*3
    fn.restype=None
    return fn
@lru_cache(maxsize=2)
def pages(rep):
    ids=labels.reshape((2,16))[rep]
    def loads(root,file,dtype):
        return np.concatenate([np.fromfile(root/file.format(i=i),dtype) for i in ids])
    p=np.concatenate([addresses(i) for i in ids])
    ends=np.r_[0,d[ids,13].cumsum()].astype('i4')
    refs=loads(E19,'64_{i}.i32','i4')
    m=loads(OLD/'results/owners-001/raw','{i}.mask.u8','u1')
    widths=np.zeros(16,'u1')
    for w in range(1,16):
        k=np.flatnonzero(w&(1<<np.arange(4)))
        widths[w]=k[-1]+1-k[0]
    assert len(p)==len(refs)==len(m)==ends[-1]
    return ids,ends,p,refs,widths[m]
def media(rep,mib,pool_mib,kind,a,stats,inputs=None):
    ids,end,p,refs,span=pages(rep) if inputs is None else inputs
    assert kind in ['full','span']
    lanes=None if kind=='full' else span.ctypes.data
    b=np.vstack([a[a[:,0]==i] for i in ids])
    assert len(a)==len(b)
    events=[]
    for g,row in enumerate(b):
        if row[1]==0:events.append((tick(row[4]),0,g))
        for k in (1,2,3):events.append((tick(row[7+k]),k,g))
    ev=np.array(sorted(events),'i8')
    out=np.zeros((len(b),8),'i8')
    stat=np.zeros(10,'i8')
    inspect_fn()(len(ids),len(b),mib*256,pool_mib*256,
           end.ctypes.data,p.ctypes.data,lanes,refs.ctypes.data,
           len(events),ev.ctypes.data,out.ctypes.data,stat.ctypes.data)
    first=b[:,1]==0
    np.testing.assert_array_equal(out[first,0],tick(b[first,5]))
    np.testing.assert_array_equal(out[:,1],tick(b[:,6]))
    np.testing.assert_array_equal(out[:,2:6],b[:,[25,13,24,15]])
    free,busy=tick(b[:,16]),tick(b[:,17])
    penalty=np.floor((1.-free/busy)*(out[:,7]-out[:,6])+.5).astype('i8')
    np.testing.assert_array_equal(penalty,tick(b[:,12]))
    np.testing.assert_array_equal(stat[6:9],stats[6:9])
    ix=[0,1,2,3,4,5,9]
    np.testing.assert_allclose(stat[ix],stats[ix]*HZ,rtol=3.e-14,atol=1.)
    return int(stat[8])
if __name__=='__main__':
    z=np.load(E20/'timeline.npz')
    for k in ('full','span'):
        key=k+'_main_0_0_0_1'
        count=sum(media(rep,2048,4096,k,a,z[key+'_stat'][rep]) for rep,a in enumerate(np.split(z[key],2)))
        assert count==31143678
        print('PASS reference',k,count,flush=True)

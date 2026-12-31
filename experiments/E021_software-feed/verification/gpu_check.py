"""Validate B64 ranks, cutoff membership, seed bit patterns, and front timing coverage."""
from fixed import *
from clock_check import ct,subprocess,tempfile,os
from statistics import median
cfg=json.loads((E/'configs/grid.json').read_text())
MODES=cfg['modes']
@lru_cache(maxsize=1)
def source_data():
    with (X/'index/SPTAGHeadVectors.bin').open('rb') as f:
        n,dim=np.fromfile(f,'i4',2)
        v=np.fromfile(f,'f4').astype('f2').astype('f4')
    assert dim==512 and v.size==n*dim and np.isfinite(v).all()
    ids=np.load(X/'directory.npz')['heads']
    counts=np.load(X/'directory.npz')['counts']
    q=np.ascontiguousarray(np.load(ROOT/'build/laion-ivf/graph-v1/query.npy')[:1024])
    assert q.shape==(1024,512) and q.dtype==np.float32
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        so=Path(temp)/'fma.so'
        subprocess.run(['g++','-std=c++17','-O3','-march=native','-fPIC','-shared',str(HERE/'scores.cpp'),'-o',str(so)],
                       check=True,env=dict(os.environ,TMPDIR=temp))
        func=ct.CDLL(str(so)).measure
        func.argtypes=[ct.c_void_p]*3+[ct.c_int,ct.c_void_p]
        func.restype=None
    return v,ids,counts,q,func
def check(folder):
    raw=E/'results'/folder/'raw'
    t=rows(guard(raw/'timing.csv'))
    r=np.load(guard(raw/'checks.npz'))
    assert int(r['peak_bytes'])<=7*2**30
    n=2 if 'smoke' in folder else 32
    reps=1 if 'profile' in folder or n<32 else cfg['repeats']
    assert len(t)==n*reps*len(MODES)
    rng=np.random.default_rng(cfg['seed'])
    times={}
    j0=0
    for j,i in enumerate(labels[:n]):
        for trial in range(reps):
            for mode in rng.permutation(MODES):
                x=t[j0];j0+=1
                assert [int(x[k]) for k in ['j','i','rep','lo','trial']]==[j,i,int(d[i,0]),int(d[i,1]),trial]
                assert x['mode']==mode and 0<int(x['pages'])<=1048576 and float(x['wall_ms'])>0
                if mode!='live':assert int(x['pages'])==d[i,13]
                if trial==0 and mode!='legacy':assert int(x['pages'])==r[mode+'_n'][j]
                times.setdefault((j,mode),[]).append(float(x['wall_ms']))
    st=np.load(X/'staged/p35.npz')
    v,ids,counts,q,func=source_data()
    for mode in ('full','span','live'):
        rank=np.array(r[mode+'_rank'],np.uint32,order='C')
        assert rank.shape==(n,64,35) and (rank<counts.size).all()
        active=r[mode+'_active']
        if mode!='live':
            assert np.array_equal(rank.reshape(-1,35),st['selected_heads'][:64*n])
            assert np.array_equal(active.reshape(-1,35),st['active'][:64*n])
        scores=np.empty_like(rank,dtype='f4')
        func(v.ctypes.data,q.ctypes.data,rank.ctypes.data,rank.size,scores.ctypes.data)
        assert np.all(np.diff(scores,axis=2)>=0)
        cap=scores[:,:,:1]*np.float32(1.8)
        keep=((scores<=cap)|(cap<=np.float32(.1)))&(counts[rank]>0)
        np.testing.assert_array_equal(keep,active)
        words=(scores[:,:,:10].view('u4').astype('u8')<<32)|ids[rank[:,:,:10]].astype('u8')
        np.testing.assert_array_equal(words,r[mode+'_seed'])
    changed=(r['live_rank']!=r['full_rank']).any(2)
    live=np.where(r['live_active'],r['live_rank'],-1)
    fixed=np.where(r['full_active'],r['full_rank'],-1)
    diff=(np.sort(live,2)!=np.sort(fixed,2)).any(2)
    print('PASS',folder,'timings',len(t),'CPU ranks, seeds',n*64*3,'live ordered/active-set diff',int(changed.sum()),int(diff.sum()),'of',n*64)
    return times
if __name__=='__main__':
    for folder in sys.argv[1:]:check(folder)

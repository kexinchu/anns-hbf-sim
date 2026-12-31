"""T080. Recompute E022 and unlimited-supply rates using the verification heap."""
import csv,ctypes as ct,hashlib,json,os,subprocess,sys,tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from functools import lru_cache
import numpy as np
V=Path(__file__).resolve().parent;E=V.parent;ROOT=E.parents[1]
def exp(n):return next(E.parent.glob(f'E{n:03d}_*'))
def read(p):return json.loads(p.read_text())
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
@lru_cache(None)
def guard(p):
    meta=read(p.parent.parent/'run.json')
    assert meta['status']=='completed' and meta['exit_code']==0 and sha(p)==meta['raw_sha256'][str(p.relative_to(ROOT))],p
    return p
def close(x,y,tol=1.e-7):assert abs(float(x)-float(y))<tol,(x,y,tol)
def compiled():
    with tempfile.TemporaryDirectory(dir=V) as tmp:
        target=Path(tmp)/'audit.so'
        subprocess.run(['g++','-std=c++17','-march=native','-Wall','-Wextra','-Werror','-O3','-fPIC','-shared',str(V/'independent.cpp'),'-o',str(target)],check=True,env={**os.environ,'TMPDIR':tmp})
        f=ct.CDLL(str(target)).inspect
        f.argtypes=[ct.c_int,ct.c_int,ct.c_int64]+[ct.c_void_p]*10;f.restype=None
        return f
hz=3000000000
def ticks(x):return np.rint(np.asarray(x)*hz).astype('i8')
def ptr(*arr):
    assert all(x.flags.c_contiguous for x in arr)
    return [x.ctypes.data for x in arr]
def prepare():
    # Cross-check every page ID and range from E016/E020 before using the
    # archived E025 concatenation. No production replay code or cost imports.
    h=exp(25)/'results/gpu-001/raw';fixture=exp(16)/'results/gpu-001/raw'
    t=np.load(guard(fixture/'trace.npz'))['data'].astype('i8')
    pages0=np.memmap(guard(fixture/'pages.i32'),'<i4','r')
    ids=np.flatnonzero((t[:,2]==64)&(t[:,3]==0))
    ids=ids[np.lexsort((t[ids,1],t[ids,0]))]
    assert np.array_equal(t[ids,1]+1024*t[ids,0],np.arange(0,2048,64))
    assert np.array_equal(t[ids,16].reshape(2,16).sum(1),[9735,9735])
    z=np.load(guard(h/'trace.npz'));cuts=z['cuts'];assert z['modes'][0]=='base'
    assert np.array_equal(np.diff(cuts),t[ids,13])
    p=np.memmap(guard(h/'old.pages.i32'),'<i4','r')
    m=np.memmap(guard(h/'masks.u8'),'u1','r')[:len(p)]
    for j,i in enumerate(ids):
        sl=slice(cuts[j],cuts[j+1])
        a,b=t[i,20],t[i,13]
        assert np.array_equal(p[sl],pages0[a:a+b])
        old=np.fromfile(guard(exp(20)/f'results/owners-001/raw/{i}.mask.u8'),'u1')
        assert np.array_equal(m[sl],old)
    widths=np.array([0]+[(i.bit_length()-(i&-i).bit_length()+1) for i in range(1,16)],'u1')[m]
    assert len(p)==31143678 and widths.sum()==69260084
    useful=np.bitwise_count(m)
    assert useful.sum()==68008274
    return p,widths,useful,ids,cuts
def source(case):
    if case.startswith('supply_'):return None,None,None
    rid,key=read(E/'configs/grid.json')['configs'][case]
    root=exp(22)/'results'/rid/'raw'
    g,=[r for r in rows(guard(root/'grid.csv')) if r['key']==key]
    archive=np.load(guard(root/'timeline.npz'))
    bill={(int(r['i']),int(r['j'])):r for r in rows(guard(root/'bills.csv'))
          if all(r[k]==g[k] for k in ('ref_run','case','path'))}
    assert len(bill)==64
    return g,archive[key],archive[key+'_stat']
def one(case,rep,engine,src):
    p,widths,useful,ids,cuts=src
    b,e=rep*16,(rep+1)*16
    sl=slice(cuts[b],cuts[e]);pg=p[sl];w=widths[sl] if case.endswith('span') else np.full(len(pg),4,'u1')
    amt=int(useful[sl].sum())*1024
    g,log,stats=source(case)
    if g is None:
        end=np.array([0,len(pg)],'i4');pub=np.zeros(1,'i8');grant=pub.copy()
        win=np.zeros((1,2),'i8');horizon=0
    else:
        z=log[32*rep:32*(rep+1)]
        order=np.lexsort((z[:,1],z[:,4]))
        y=z[order]
        np.testing.assert_array_equal(y[::2,0],ids[b:e])
        pub=ticks(y[:,4])
        grant=np.maximum(pub,np.r_[0,0,ticks(z[:-2,10])])
        end=np.r_[0,np.cumsum(y[:,14])].astype('i4')
        assert np.array_equal(np.diff(end)[::2],np.full(16,524288))
        win=np.ascontiguousarray(ticks(z[:,8:10]))
        horizon=int(ticks(z[-1,10]))
    groups=len(pub);assert end[-1]==len(pg)
    issued=np.zeros(groups,'i8');ready=issued.copy();busy=issued.copy()
    x=np.zeros(13,'i8')
    engine(groups,int('nobank' in case),horizon,*ptr(end,pg,w,pub,grant,issued,ready,x,win,busy))
    if g:
        np.testing.assert_array_equal(issued[::2],ticks(y[::2,5]))
        np.testing.assert_array_equal(ready,ticks(y[:,6]))
        np.testing.assert_array_equal(x[[0,1,4,5,3]],ticks(stats[rep,:5]))
        close(x[2]/hz,stats[rep,5])
        loss=1-ticks(z[:,16])/ticks(z[:,17])
        assert abs(np.rint(busy*loss)-ticks(z[:,12])).max()<=1
    n=len(pg)
    assert x[3]+x[4]+x[5]==x[0] and x[2]==sum(x[6:12])
    assert abs(x[7]/3e6/n-20)<1e-9 and w.sum()*1024==x[11]
    print('PASS',case,rep,len(pg),f'{amt*3000/x[0]:.6f} GB/s',flush=True)
    return case,rep,x,n,amt
def metrics(cases):
    src=prepare();engine=compiled();outs={}
    with ThreadPoolExecutor(2) as pool:
        for case,rep,x,n,amt in pool.map(lambda t:one(t[0],t[1],engine,src),[(c,r) for c in cases for r in range(2)]):
            outs[case+'_'+str(rep)]=np.r_[x,n,amt]
    return outs
def summarize(x):
    n,amt=map(int,x[-2:]);wall=int(x[0]);v=wall/hz
    queue={k:float(t)/n/3e6 for k,t in zip(('bank_us','sense_us','link_queue_us','link_tx_us','rx_queue_us','rx_write_us'),x[6:12])}
    return dict(ms=v,pages=n,useful_bytes=amt,wire_bytes=int(x[11]),avg_qd=x[2]/wall,live_pct=x[1]/wall*100,
        full_pct=x[3]/wall*100,blocked_pct=x[4]/wall*100,dry_pct=x[5]/wall*100,residence_us=x[2]/n/3e6,
        **queue,bank_conflicts_pct=x[12]/n*100,mean_sensing=x[7]/wall,wire_gbs=x[11]*3000/wall,useful_gbs=amt*3000/wall)
if __name__=='__main__':
    cfg=read(E/'configs/grid.json')
    cases=['supply_span','supply_full','supply_nobank_span']+list(cfg['configs'])
    outs=metrics(cases)
    for case in cases:print(case,summarize(outs[case+'_0']+outs[case+'_1']))
    if '--save' in sys.argv:
        with (V/'independent.npz').open('xb') as f:np.savez_compressed(f,**outs)
    else:
        previous=np.load(V/'independent.npz');assert set(previous.files)==set(outs)
        for k,t in outs.items():np.testing.assert_array_equal(t,previous[k])

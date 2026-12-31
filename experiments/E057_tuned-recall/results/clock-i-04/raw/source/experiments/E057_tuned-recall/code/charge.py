"""Price local synthetic CAGRA stages at distinct batch widths, with private page maps."""
from pathlib import Path
import numpy as np, sys, json
import cupy as cp
from cagra_grid import SHAPES
dest=Path(sys.argv[1])
print(cp.__version__,cp.cuda.runtime.runtimeGetVersion(),cp.cuda.runtime.getDeviceProperties(0)['name'],SHAPES,flush=True)
module=cp.RawModule(code=Path(__file__).with_suffix('.cu').read_text(),options=('--std=c++17',))
plan,score,finish=[module.get_function(k) for k in ('plan','score','finish')]
rng=np.random.default_rng(5701)
x=cp.random.RandomState(555).uniform(-1,1,(65536,512),dtype=cp.float32).astype(cp.float16)
pages=cp.empty(2097152,cp.uint32);count=cp.zeros(1,cp.uint32)
mapping=np.load("build/tier30/graph/ace/dataset_mapping.npy",mmap_mode="r")
original=cp.asarray(mapping)
stream=cp.cuda.Stream(non_blocking=True)
measure={}
for B in SHAPES:
    ids=cp.asarray(rng.choice(30000000,B*128,replace=False).astype(np.uint32))
    # Force a cross-query duplicate in both plans, verify it is charged twice.
    ids[128]=ids[0]
    seen=cp.empty(B*32768,cp.uint32);directory=cp.empty_like(seen)
    q=cp.asarray(rng.uniform(-.5,.5,(B,512)).astype('f4'))
    old=cp.asarray(np.sort(rng.uniform(100,360,(B,256)).astype('f4')))
    out=cp.empty_like(old);parents=cp.empty(2*B,cp.uint32)
    refs=cp.asarray(rng.integers(0,30000000,size=(96,B*256),dtype='u4'))
    dst=cp.empty(10*B,'u4');dist=cp.empty(10*B,'f4')
    def clear():
        seen.fill(0xffffffff);directory.fill(0xffffffff);count.fill(0)
    def issue(name,m,k):
        if name=='score':
            score((B,),(256,),(x,q,ids,old,out,parents,np.int32(m),np.int32(128*B*k)))
        elif name=='clear':clear()
        elif name=='finish':finish(((10*B+63)//64,),(64,),(original,refs,old,dst,dist,np.int32(k*B*256),np.int32(B)))
        else:plan((B,),(128,),(ids,seen,directory,pages,count,np.uint32(4799*k),np.int32(m),np.int32(4 if name=='adj' else 2)))
    for key,m,scale,base in [('adj',2,16,7500000),('vec',128,4,0)]:
        clear();issue(key,m,0)
        ref=np.concatenate([np.unique(row[:m]//scale+base) for row in ids.get().reshape(B,128)])
        assert np.array_equal(np.sort(ref),np.sort(pages[:int(count.get()[0])].get()))
    for m in [8,32,64,96,128]:
        issue('score',m,0)
        d=((x[:B*128].get().astype('f4').reshape(B,128,512)[:,:m]-q.get()[:,None])**2).sum(-1)
        ref=np.sort(np.c_[old.get(),d])[:,:256]
        np.testing.assert_allclose(out.get(),ref,rtol=1e-5)
    issue('finish',0,0)
    assert np.array_equal(dst.get(),mapping[refs[0].get().reshape(B,256)[:,:10]].ravel())
    assert np.array_equal(dist.get(),old.get()[:,:10].ravel())
    cp.cuda.Device().synchronize()
    row={}
    with stream:
        for name,m in [('clear',0),('adj',2),('vec',128),('finish',0)]+[('score',k) for k in range(8,129,8)]:
            clear();issue(name,m,0);stream.synchronize()
            stream.begin_capture()
            for i in range(96):issue(name,m,i)
            graph=stream.end_capture()
            start,end=cp.cuda.Event(),cp.cuda.Event()
            samples=[]
            for rep in range(12):
                clear()
                start.record(stream);graph.launch(stream);end.record(stream);end.synchronize()
                samples.append(cp.cuda.get_elapsed_time(start,end)*1e3/96)
            row[name+str(m)]=samples
    measure[B]=row
    print(B,{k:round(float(np.median(v[3:])),3) for k,v in row.items()},flush=True)
(dest/'price.json').write_text(json.dumps(measure,indent=2))

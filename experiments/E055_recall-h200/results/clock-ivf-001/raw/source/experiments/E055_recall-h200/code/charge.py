"""Calibrate CAGRA-style wave kernels, synthetic work only. Scale by E047 small-grid rule."""
from pathlib import Path
import numpy as np, sys, json
import cupy as cp
dest=Path(sys.argv[1])
print(cp.__version__,cp.cuda.runtime.runtimeGetVersion(),cp.cuda.runtime.getDeviceProperties(0)['name'],flush=True)
module=cp.RawModule(code=Path(__file__).with_suffix('.cu').read_text(),options=('--std=c++17',))
plan=module.get_function('plan')
score=module.get_function('score')
rng=np.random.default_rng(5501)
ids=cp.asarray(rng.choice(30000000,512,replace=False).astype(np.uint32))
seen=cp.empty(131072,cp.uint32);directory=cp.empty_like(seen);pages=cp.empty(65536,cp.uint32);count=cp.zeros(1,cp.uint32)
x=cp.random.RandomState(555).uniform(-1,1,(65536,512),dtype=cp.float32).astype(cp.float16)
q=cp.asarray(rng.uniform(-.5,.5,(4,512)).astype('f4'))
old=cp.asarray(np.sort(rng.uniform(100,360,(4,256)).astype('f4')))
out=cp.empty_like(old);parents=cp.empty(8,cp.uint32)
def clear():
    seen.fill(0xffffffff);directory.fill(0xffffffff);count.fill(0)
def issue(name,m,k):
    if name=='score':
        score((4,),(256,),(x,q,ids,old,out,parents,np.int32(m),np.int32(512*k)))
    elif name=='clear':clear()
    else:
        plan((4,),(128,),(ids,seen,directory,pages,count,np.uint32(4799*k),np.int32(m),np.int32(4 if name=='adj' else 2)))
clear()
issue('vec',128,0)
assert count.get()[0]==len(np.unique(ids.get()//4))
assert set(pages[:int(count.get()[0])].get())==set(ids.get()//4)
clear()
issue('adj',2,0)
assert set(pages[:int(count.get()[0])].get())==set(ids.get().reshape(4,128)[:,:2].ravel()//16+7500000)
for m in [8,32,64,96,128]:
    issue('score',m,0)
    d=((x[:512].get().astype('f4').reshape(4,128,512)[:,:m]-q.get()[:,None])**2).sum(-1)
    ref=np.sort(np.c_[old.get(),d])[:,:256]
    np.testing.assert_allclose(out.get(),ref,rtol=1e-5)
print('verified plans, four squared-L2 pools, 5 shapes',flush=True)
stream=cp.cuda.Stream(non_blocking=True)
cp.cuda.Device().synchronize()
measure={}
with stream:
    for name,m in [('clear',0),('adj',2),('vec',128)]+[('score',k) for k in range(8,129,8)]:
        # Capture the repeated launches to avoid billing Python launch gaps.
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
        measure[name+str(m)]=samples[3:]
        print(name,m,np.median(samples[3:]),flush=True)
(dest/'price.json').write_text(json.dumps(measure,indent=2))

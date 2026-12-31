"""Second pass plus calibration of final projected Top-10 ID mapping, not used for quality."""
import runpy,sys,json
from pathlib import Path
import cupy as cp,numpy as np
runpy.run_path(str(Path(__file__).with_name('charge.py')),run_name='__main__')
rng=np.random.default_rng(5501)
path=Path('build/tier30/graph/ace/dataset_mapping.npy')
m=np.load(path,mmap_mode='r')
original=cp.asarray(m)
ids=cp.asarray(rng.integers(0,30_000_000,size=(96,1024),dtype='u4'))
d=cp.arange(1024,dtype=cp.float32)
dst=cp.empty(40,'u4')
out=cp.empty(40,'f4')
fun=cp.RawKernel(Path(__file__).with_suffix('.cu').read_text(),'finish')
def one(i):fun((1,),(64,),(original,ids,d,dst,out,np.int32(i*1024)))
one(0)
assert np.array_equal(dst.get(),m[ids[0].get().reshape(4,256)[:,:10]].ravel())
assert np.array_equal(out.get(),d.get().reshape(4,256)[:,:10].ravel())
s=cp.cuda.Stream(non_blocking=True)
times=[]
with s:
    s.begin_capture()
    for i in range(96):one(i)
    g=s.end_capture()
    a,b=cp.cuda.Event(),cp.cuda.Event()
    for k in range(12):
        a.record(s);g.launch(s);b.record(s);b.synchronize()
        times.append(cp.cuda.get_elapsed_time(a,b)*1e3/96)
Path(sys.argv[1],'finish.json').write_text(json.dumps({'finish':times[3:]}))
print('Mapped top-10 per query',np.median(times[3:]))

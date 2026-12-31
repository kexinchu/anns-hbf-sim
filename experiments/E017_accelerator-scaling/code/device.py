"""Nsight calibration only. Device costs are applied to unprofiled E016 timings."""
from pathlib import Path
import json,sys,subprocess,gc,os
import numpy as np
import cupy as cp
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]/'E016_batch-flow/code'))
import marked as m
out=Path(sys.argv[1])
cfg=json.loads((here.parent/'configs/model.json').read_text())
probe=sys.argv[2]=='probe'
p=cp.cuda.runtime.getDeviceProperties(0)
dev={k:(v.decode() if isinstance(v,bytes) else int(v)) for k,v in p.items() if k in ['name','multiProcessorCount','major','minor','memoryBusWidth','clockRate','memoryClockRate','totalGlobalMem','l2CacheSize']}
print('device',dev,flush=True)
mod=cp.RawModule(code=(here/'throughput.cu').read_text())
def micro(fn_name,n,count,argv):
    f=mod.get_function(fn_name)
    events=[cp.cuda.Event() for _ in range(22)]
    for ev in events:
        ev.record()
        f((n//256,),(256,),argv)
    cp.cuda.Stream.null.synchronize()
    elapsed=[cp.cuda.get_elapsed_time(a,b) for a,b in zip(events[3:],events[4:])]
    return dict(ms=elapsed,rate=float(count/np.median(elapsed)))
def check():
    dst=cp.empty(1<<19,'f4')
    fp=micro('fma12',len(dst),len(dst)*2*768*12/1e9,(dst,np.float32(.9999),np.float32(.0001)))
    assert np.isfinite(dst.get()).all()
    buf=cp.empty((1<<24,4),'u4')
    wr=micro('stream_write',len(buf),buf.nbytes/1e6,(buf,np.uint32(9812)))
    assert buf[-1,0].get()==9812+len(buf)-1
    dev.update(fma_tflops=fp,write_gbs=wr)
    print('FMA TFLOPS',fp['rate'],'write GB/s',wr['rate'],flush=True)
check()
cp.get_default_memory_pool().free_all_blocks()
(out/'device.json').write_text(json.dumps(dev,indent=2)+'\n')
if probe:
    m.badge='probe'
    m.push('copy')
    cp.arange(1024,dtype='f4').get()
    m.pop()
    sys.exit(0)
grid=cfg['profile_sizes']
m.CFG['batch']=sorted(set(grid)|{b//2 for b in grid if b>1})
b=m.Profile()
# B64 is the superset of every queried group here, checked by E016.
rng=np.random.default_rng(cfg['seed'])
rows=[]
for rep,lo in enumerate(cfg['profile_groups']):
    b.prepare(lo,rep)
    seq=[(s,k) for s in grid for k in range(1+(s>1))]
    rng.shuffle(seq)
    for i,(s,k) in enumerate(seq):
        m.badge=f'p{rep}b{s}s{k}'
        row,pages,z,g,mask=b.run(lo,s,rep,k)
        rows.append(row)
    print('calibration completed',rep,len(rows),flush=True)
np.savez(out/'cost.npz',data=rows)
os.close(b.fd)
del b
gc.collect()
cp.get_default_memory_pool().free_all_blocks()

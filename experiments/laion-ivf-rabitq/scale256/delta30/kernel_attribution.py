"""Pinned-NVCC ablations over the same batch, with a shared GPU lock in the caller."""
import argparse
import ctypes as C
import json
import os
from pathlib import Path
from time import perf_counter_ns
import cupy as cp
import numpy as np
from run import native,check
from stream30.prefix import CompactIndex
from kernel import NativeDelta
from kernel_build import OUT

p=argparse.ArgumentParser()
p.add_argument('--compact',action='store_true')
p.add_argument('--repeats',type=int,default=32)
a=p.parse_args()
q=np.load('build/laion-ivf/graph-v1/query.npy')[:4]
path=Path('build/laion-ivf/scale/data/30m.short.bin')
if a.compact:
    idx=CompactIndex(path)
    out=Path('/tmp')/f'delta-attrs-{os.getpid()}.bin'
    idx.write(out,q)
    path=out
res={}
for label,kwargs in [('compiled_out',dict(no_publish=True)),('gate_empty',dict(gate=-np.inf)),
                     ('device_only',dict(release=False)),('published',dict()),
                     ('epilogue_empty',dict(epilogue=True,gate=-np.inf)),
                     ('epilogue_device',dict(epilogue=True,release=False)),
                     ('epilogue_published',dict(epilogue=True)),
                     ('epilogue_cta_commit',dict(epilogue=True,cta_commit=True))]:
    n=NativeDelta(4,nvcc=True,small=a.compact,fast_reset=True,**kwargs)
    lib=native(n.library)
    h=C.c_void_p()
    check(lib,lib.ivf_open(bytes(path),0,C.byref(h)))
    gq=cp.asarray(q)
    ids=cp.empty((4,512),'i8')
    ds=cp.empty((4,512),'f4')
    begin_event=cp.cuda.Event()
    end_event=cp.cuda.Event()
    data=[]
    for i in range(a.repeats+5):
        pair={}
        for enabled in ([False,True] if i%2 else [True,False]):
            begin_event.record()
            lo=perf_counter_ns()
            n.begin(enabled)
            check(lib,lib.ivf_search(h,480,4,512,gq.data.ptr,ids.data.ptr,ds.data.ptr))
            end_event.record(); end_event.synchronize()
            hi=perf_counter_ns()
            pair[enabled]=[cp.cuda.get_elapsed_time(begin_event,end_event)*1000,(hi-lo)*1e-3]
            got=ids.get()
            if enabled:
                pages,_=n.end()
                delta=got
            else:
                orig=got
        if i>=5:
            assert all(set(x)==set(y) for x,y in zip(delta,orig))
            data.append(np.asarray(pair[True])-pair[False])
    arr=np.array(data)
    res[label]=dict(gpu_median_us=float(np.median(arr[:,0])),host_median_us=float(np.median(arr[:,1])),
                    gpu_mean_us=float(arr[:,0].mean()),events=len(pages))
    print(label,res[label],flush=True)
    lib.ivf_close(h)
    n.close()
if a.compact:out.unlink()
(OUT/('ablation_compact.json' if a.compact else 'ablation_full.json')).write_text(json.dumps(res,indent=2)+'\n')

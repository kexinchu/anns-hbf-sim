"""Paired short-stage attribution. Residency mode is always recorded."""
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
p.add_argument('--nvcc',action='store_true')
p.add_argument('--repeats',type=int,default=40)
args=p.parse_args()
q=np.load('build/laion-ivf/graph-v1/query.npy')[:4]
path=Path('build/laion-ivf/scale/data/30m.short.bin')
if args.compact:
    idx=CompactIndex(path)
    out=Path('/tmp')/f'delta-micro-{os.getpid()}.bin'
    idx.write(out,q)
    path=out
results={}
for label,skip,fast in [('recompile_only',True,False),('published',False,False),('published_fast_reset',False,True)]:
    n=NativeDelta(4,small=args.compact,no_publish=skip,fast_reset=fast,nvcc=args.nvcc)
    lib=native(n.library)
    h=C.c_void_p()
    check(lib,lib.ivf_open(bytes(path),0,C.byref(h)))
    gq=cp.asarray(q)
    ids=cp.empty((4,512),'i8')
    scores=cp.empty((4,512),'f4')
    rows=[]
    for repeat in range(args.repeats+5):
        pair={}
        for enabled in ([True,False] if repeat%2 else [False,True]):
            t0=perf_counter_ns()
            n.begin(enabled)
            t1=perf_counter_ns()
            check(lib,lib.ivf_search(h,480,4,512,gq.data.ptr,ids.data.ptr,scores.data.ptr))
            cp.cuda.Stream.null.synchronize()
            t2=perf_counter_ns()
            if enabled:
                pages,_=n.end()
            pair[str(enabled)]=[(t1-t0)/1000,(t2-t0)/1000]
        if repeat>=5:
            rows.append(np.array(pair['True'])-pair['False'])
    a=np.array(rows)
    results[label]={'paired_median_begin_us':float(np.median(a[:,0])),
                    'paired_median_scan_us':float(np.median(a[:,1])),
                    'paired_mean_scan_us':float(np.mean(a[:,1]))}
    print(label,results[label],flush=True)
    lib.ivf_close(h)
    n.close()
if args.compact:out.unlink()
(OUT/('micro_'+('compact' if args.compact else 'full')+('_nvcc' if args.nvcc else '')+'.json')).write_text(json.dumps(results,indent=2)+'\n')

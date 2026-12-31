"""Estimate a cold admission gate from the disjoint 256 calibration embeddings."""
import ctypes as C
import json
from pathlib import Path
import cupy as cp
import numpy as np
from run import native,check
from kernel_build import OUT,build

lib=native(build())
h=C.c_void_p()
check(lib,lib.ivf_open(b'build/laion-ivf/scale/data/30m.short.bin',0,C.byref(h)))
q=np.load('build/laion-ivf/data/query.npy')[128:384]
gpu=cp.empty((4,512),'f4')
ids=cp.empty((4,512),'i8')
dst=cp.empty((4,512),'f4')
kth=[]
for i in range(0,len(q),4):
    gpu.set(q[i:i+4])
    check(lib,lib.ivf_search(h,480,4,512,gpu.data.ptr,ids.data.ptr,dst.data.ptr))
    kth.extend(dst.get().max(axis=1).tolist())
lib.ivf_close(h)
gate=float(np.median(kth))
result={'gate':gate,'quantiles':np.quantile(kth,[0,.1,.25,.5,.75,.9,1]).tolist(),
        'source':'build/laion-ivf/data/query.npy','start':128,'stop':384,'kth':512,'nprobe':480}
(OUT/'calibration.json').write_text(json.dumps(result,indent=2)+'\n')
print(result)

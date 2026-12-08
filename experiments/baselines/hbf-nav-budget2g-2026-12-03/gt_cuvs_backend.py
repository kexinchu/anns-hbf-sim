"""Official cuVS26.10 FP32 brute-force adapter; explicit buffers and device sync."""
import os
os.environ['NVIDIA_TF32_OVERRIDE']='0'
import cupy as cp
import numpy as np
import cuvs
from cuvs.neighbors import brute_force
class Flat:
    def __init__(self,base,gpu):
        cp.cuda.Device(gpu).use()
        self.x=cp.asarray(base,dtype=cp.float32)
        cp.cuda.runtime.deviceSynchronize()
        self.index=brute_force.build(self.x,metric='sqeuclidean')
        cp.cuda.runtime.deviceSynchronize()
    def search(self,queries,k):
        q=cp.asarray(queries,dtype=cp.float32);ids=cp.empty((len(q),k),dtype=cp.int64);dist=cp.empty((len(q),k),dtype=cp.float32)
        cp.cuda.runtime.deviceSynchronize()
        brute_force.search(self.index,q,k,neighbors=ids,distances=dist)
        cp.cuda.runtime.deviceSynchronize()
        return cp.asnumpy(dist),cp.asnumpy(ids)
    def close(self):
        del self.index;del self.x;cp.cuda.runtime.deviceSynchronize();cp.get_default_memory_pool().free_all_blocks()
def tiny(base,query,gpu):
    x=np.ascontiguousarray(base[:8192]);q=np.ascontiguousarray(query[:8]);idx=Flat(x,gpu);d,ids=idx.search(q,100);idx.close()
    assert ids.dtype==np.int64 and d.dtype==np.float32 and np.all((ids>=0)&(ids<len(x)))
    maxerr=0.;rows=[]
    for j in range(len(q)):
        f64=np.sum((x.astype('f8')-q[j].astype('f8'))**2,axis=1)
        f32=np.sum((x-q[j])**2,axis=1,dtype='f4')
        order=np.lexsort((np.arange(len(x)),f64));threshold=f64[order[99]]
        assert len(np.unique(ids[j]))==100
        assert np.all(f64[ids[j]]<=threshold+1e-5*max(1,threshold))
        err=float(np.max(np.abs(d[j]-f64[ids[j]])));maxerr=max(maxerr,err)
        assert np.allclose(d[j],f64[ids[j]],rtol=1e-4,atol=1e-5)
        assert np.allclose(d[j],f32[ids[j]],rtol=1e-4,atol=1e-5)
        rows.append(dict(query=j,fp64_top100_threshold=float(threshold),fp64_top100_set_equal=bool(set(ids[j])==set(order[:100])),max_absolute_distance_error=err))
    return dict(passed=True,method='Official cuVS FP32 brute_force, explicit int64/float32 output buffers, device sync before and after APIs',cuvs_version=cuvs.__version__,rows=rows,max_absolute_distance_error=maxerr,NVIDIA_TF32_OVERRIDE=os.environ['NVIDIA_TF32_OVERRIDE'])

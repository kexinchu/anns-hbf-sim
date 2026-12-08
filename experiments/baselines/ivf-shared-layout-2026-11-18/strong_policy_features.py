"""Shared paid feature definitions for extraction and real closed-loop serving."""
import numpy as np

def compile_full8():
    import cupy as cp
    from partial_adc_fixed6 import PARTIAL_SOURCE
    kernel=cp.RawKernel('#define ACTIVE_MASK 255\n'+PARTIAL_SOURCE,'partial_full')
    kernel.compile()
    return kernel

def geometry_features(q,cells,centers):
    assert q.shape==(128,) and q.dtype==np.float32
    d=((centers-q.reshape(2,1,64))**2).sum(2,dtype='f4')
    ordered=np.sort(d[0,cells//1024]+d[1,cells%1024])[:101]
    return np.asarray([float(ordered[0])]+[
        float(ordered[i-1]/max(float(ordered[0]),1e-12))
        for i in range(10,101,10)],dtype='f8')

def runtime_features(selector,scores,stream):
    import cupy as cp
    with stream:
        # A separate, frozen value-only selector avoids unnecessary position-tie
        # repair. Missing support is an explicit gate failure, never a fallback.
        values=selector.nearest10_values(scores)
        assert values.shape==(10,) and values.dtype==cp.float32
        small=cp.sort(values)
        vals=cp.asnumpy(small,stream=stream)
    stream.synchronize()
    return np.asarray([float(vals[0]),float(vals[-1]),
                       float(vals[0]/max(float(vals[-1]),1e-12))],dtype='f8')

def assemble_features(q,geometry,runtime,n):
    assert geometry.shape==(11,) and runtime.shape==(3,)
    result=np.r_[q.astype('f8'),geometry,runtime,float(n)]
    assert result.shape==(143,) and np.isfinite(result).all()
    return result

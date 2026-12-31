"""Full-resident gate-on/gate-off crossover on one pinned scan binary."""
import ctypes as C
from itertools import permutations
import json
from pathlib import Path
import random
import time
import cupy as cp
import numpy as np
from online import Monitor, Spill
from kernel import NativeDelta
from kernel_build import OUT
from run import check

def main():
    monitor=Monitor()
    monitor.wait_idle()
    try:
        n=NativeDelta(4,nvcc=True,fast_reset=True,epilogue=True)
        base=Spill(30,library=n.library)
        qgpu=cp.asarray(base.q[256:])
        ids=cp.empty((4,512),'i8')
        scores=cp.empty((4,512),'f4')
        dev=C.c_void_p()
        cudart=C.CDLL('libcudart.so.12')
        cudart.cudaHostGetDevicePointer.argtypes=[C.POINTER(C.c_void_p),C.c_void_p,C.c_uint]
        assert not cudart.cudaHostGetDevicePointer(C.byref(dev),n.ring_ptr,0)
        begin,end=cp.cuda.Event(),cp.cuda.Event()
        arms=('native','empty','enabled')
        orders=list(permutations(range(3)))
        raw=np.empty((6,256,3,2),'f8')
        phases=np.empty((6,256,3),'i4')
        def sample(row,arm):
            gate=n.gate if arm==2 else -np.inf
            n.lib.delta_bind(n.fn.kernel.ptr,n.state.data.ptr,dev,float(gate),4)
            q=qgpu[4*row:4*row+4]
            start=time.perf_counter_ns()
            begin.record()
            n.begin(arm!=0)
            check(base.lib,base.lib.ivf_search(base.handle,480,4,512,q.data.ptr,ids.data.ptr,scores.data.ptr))
            end.record()
            end.synchronize()
            stop=time.perf_counter_ns()
            return (cp.cuda.get_elapsed_time(begin,end)*1e3,(stop-start)/1e3)
        for i in range(30):
            sample(i%4,i%3)
        base.memory()
        start=time.perf_counter_ns()
        for repeat in range(6):
            rows=list(range(256))
            random.Random(12545+repeat).shuffle(rows)
            for row in rows:
                order=orders[(repeat+row)%6]
                for place,arm in enumerate(order):
                    raw[repeat,row,arm]=sample(row,arm)
                    phases[repeat,row,arm]=place
            if any(t>=start and other for t,other in monitor.samples):
                return 75
        assert len(monitor.samples)>4 and not any(t>=start and other for t,other in monitor.samples)
        dest=OUT/'gate_control.npz'
        np.savez(dest,latency_us=raw,order=phases,arms=arms)
        out={'repeats':6,'queries':1024,'batches':256,'peak_gib':base.peak/2**30,'gate':n.gate,
             'clock':'CUDA events around same IVF call and host begin/end; six permutations per microbatch',
             'mean_gpu_stage_us':dict(zip(arms,raw[:,:,:,0].mean(axis=(0,1)).tolist()))}
        rng=np.random.default_rng(675148)
        for label,left,right in [('publish_minus_empty',2,1),('publish_minus_native',2,0),('empty_minus_native',1,0)]:
            delta=raw[:,:,left]-raw[:,:,right]
            # Resample whole query microbatches jointly over all six crossovers.
            grouped=delta.mean(axis=0)
            boot=grouped[rng.integers(256,size=(4000,256))].mean(axis=1)
            out[label]={'gpu_mean_us':float(grouped[:,0].mean()),
                        'row_bootstrap_95_us':np.percentile(boot[:,0],[2.5,97.5]).tolist(),
                        'gpu_median_of_row_means_us':float(np.median(grouped[:,0])),
                        'repeated_sweep_mean_gpu_us':delta[:,:,0].mean(axis=1).tolist(),
                        'host_mean_us':float(grouped[:,1].mean()),
                        'host_row_bootstrap_95_us':np.percentile(boot[:,1],[2.5,97.5]).tolist()}
        (OUT/'gate_control.json').write_text(json.dumps(out,indent=2)+'\n')
        print(json.dumps(out,indent=2),flush=True)
        return 0
    finally:
        monitor.finish()

if __name__=='__main__':raise SystemExit(main())

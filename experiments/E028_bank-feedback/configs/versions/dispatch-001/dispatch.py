"""Marginal CQ validation and doorbell cost per feedback group, not the predicate."""
from pathlib import Path
import sys,csv,time,json
import cupy as cp
import numpy as np
out=Path(sys.argv[1])
grains=json.loads(Path(__file__).with_name('grid.json').read_text())['grains']
mod=cp.RawModule(code=r"""
extern "C" __global__ void cq(const volatile unsigned *ack, unsigned *errors,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<n && ack[i] != i+1) atomicAdd(errors,1u);
}
extern "C" __global__ void publish(const unsigned *errors, volatile unsigned *doorbell, int n){
 if(threadIdx.x==0){__threadfence_system(); *doorbell=(*errors==0?n:0);}
}
""")
cq=mod.get_function('cq')
pub=mod.get_function('publish')
s=cp.cuda.Stream(non_blocking=True)
print(cp.__version__,cp.cuda.runtime.runtimeGetVersion(),cp.cuda.runtime.getDeviceProperties(0)['name'])
graphs={}
with s:
    ack=cp.arange(1,max(grains)+1,dtype=cp.uint32)
    err=cp.zeros(1,dtype=cp.uint32)
    word=cp.zeros_like(err)
    def launch(n):
        cq(((n+255)//256,),(256,),(ack,err,np.int32(n)))
        pub((1,),(32,),(err,word,np.int32(n)))
    for n in grains:
        launch(n)
        s.synchronize()
        s.begin_capture()
        launch(n)
        graphs[n]=s.end_capture()
    t0=cp.cuda.Event()
    t1=cp.cuda.Event()
    with (out/'dispatch.csv').open('x') as f:
        w=csv.writer(f)
        w.writerow(['grain','trial','device_us','wall_us','charge_us'])
        rng=np.random.default_rng(28)
        for j in range(-3,15):
            for n in rng.permutation(grains).tolist():
                graph=graphs[n]
                cnt=128
                s.synchronize()
                start=time.perf_counter_ns()
                t0.record(s)
                for i in range(cnt):graph.launch(s)
                t1.record(s)
                t1.synchronize()
                wall=(time.perf_counter_ns()-start)/cnt/1000
                dev=cp.cuda.get_elapsed_time(t0,t1)*1000/cnt
                assert int(word.get()[0])==n and not err.get()[0]
                # Preserve small-graph fixed cost. Extrapolate incremental size separately.
                w.writerow([n,j,dev,wall,max(wall,dev)])
                if j==14:print(n,wall,dev)

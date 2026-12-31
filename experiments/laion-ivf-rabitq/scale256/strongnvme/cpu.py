"""Alternative local exact scoring on the NVMe DMA buffer. GPU still generates IDs."""
import ctypes as ct
import json
import sys
import time

import numpy as np
import benchmark
from load import forecast
from reader import OUT, P, check

DEST=OUT/'cpu'


def install(ep):
    host=ct.CDLL('build/strongdram/host.so')
    host.cpu_rerank.argtypes=[ct.c_void_p]*5+[ct.c_int]*2
    host.cpu_rerank.restype=None
    exact=np.empty((128,256),dtype='f4')
    res=np.empty((128,10),dtype='i8')
    gpu_request=ep.request
    threads={b:1 for b in (1,2,4,8)}

    def request(start,b,mode):
        workers=threads[b]
        if not workers:return gpu_request(start,b,mode)
        t=time.perf_counter_ns()
        ep.mode=mode
        dev,_=ep.search(start,b,P[ep.count],256)
        ids=dev.get()
        pages,inverse=np.unique(ids.ravel()//4,return_inverse=True)
        pages=pages.astype('i4')
        check(ep.disk.disk_read(pages.ctypes.data,len(pages),ep.host.ctypes.data))
        slots=(4*inverse+ids.ravel()%4).astype('i8',copy=False)
        host.cpu_rerank(ep.host.ctypes.data,slots.ctypes.data,ep.q[start:start+b].ctypes.data,
                        exact.ctypes.data,res.ctypes.data,b,workers)
        winners=res[:b]
        answer=4*pages[winners//4].astype('i8')+winners%4
        return (time.perf_counter_ns()-t)/1e6,answer,len(pages),0.

    reference=np.load(benchmark.TRACE/f'{ep.count}m.strict.answers.npy')
    ep.request=request
    for b in threads:
        result=request(256,b,'nvme')[1]
        assert np.array_equal(np.sort(reference[:b]),np.sort(result))
    return threads


def cpu_run(n):
    ep=benchmark.factory(n)
    workers=install(ep)
    data={}
    for b in (1,2,4,8):
        rng=np.random.default_rng(284+b)
        order=rng.permutation(256//b)*b
        measurements={w:[] for w in (0,1,4,8)}
        for q in order:
            for w in rng.permutation((0,1,4,8)):
                workers[b]=int(w)
                measurements[w].append(ep.request(q,b,'nvme')[0])
        chosen=min((1,4,8),key=lambda w:np.mean(measurements[w]))
        workers[b]=chosen
        data[b]=dict(selected=chosen,mean_ms={w:np.mean(t) for w,t in measurements.items()},
                     predicted_gpu=forecast(measurements[0],b),predicted_cpu=forecast(measurements[chosen],b))
        print('cpu calibration',n,b,data[b],flush=True)
    DEST.mkdir(exist_ok=True)
    (DEST/f'{n}m.calibration.json').write_text(json.dumps(data,indent=2))
    # Independent online verification retains the faster passing location after both
    # complete. The same native reader and frozen IDs are used for every location.
    benchmark.OUT=DEST
    benchmark.factory=lambda count:ep
    gpu=json.loads((OUT/f'{n}m.load.json').read_text())['best']
    benchmark.run(n,competing_rate=gpu['rate'] if gpu else 0)


if __name__=='__main__':cpu_run(int(sys.argv[1]))

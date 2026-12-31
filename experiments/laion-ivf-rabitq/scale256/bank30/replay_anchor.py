"""Measure the location of an IVF call inside the live endpoint's cold-gate interval."""
import fcntl
from pathlib import Path
import sys
from time import perf_counter_ns as clock
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"delta30"))
import online
from stages import Monitor

OUT=Path("build/bank30/results/phase_anchor.npz")


def measure():
    ep=online.Endpoint(kernel_options=dict(nvcc=True,fast_reset=True,epilogue=True))
    b=ep.bench
    native=b.lib.ivf_search
    stamps=[]
    def timed(*args):
        stamps.append(clock())
        rc=native(*args)
        # ivf_search returns while the short scan is still in flight. Align the
        # fingerprint with kernel_trace.case, which explicitly waits on this stream.
        stream.synchronize()
        stamps.append(clock())
        return rc
    b.lib.ivf_search=timed
    class ColdReady(Exception):
        pass
    class ColdGate:
        def synchronize(self):
            stream.synchronize()
            stamps.append(clock())
            raise ColdReady
    stream=b.stream.stream
    b.stream=ColdGate()
    def call(row):
        stamps.clear()
        stamps.append(clock())
        ep.publisher.begin(True)
        stamps.append(clock())
        try:
            b.request(256+int(row)*4,4,"hbf-256")
        except ColdReady:
            pass
        assert len(stamps)==5
        return np.diff(stamps)
    for i in range(16):
        call(i)
    values=np.zeros((5,256,4),"i8")
    for k in range(5):
        for row in np.random.default_rng(92+k).permutation(256):
            values[k,row]=call(row)
    b.memory()
    return values,b.peak


def main():
    m=Monitor()
    try:
        m.wait_idle()
        with (online.DATA/"30m.gpu.lock").open("a") as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            m.wait_idle()
            mark=len(m.samples)
            val,peak=measure()
            if any(other for _,other in m.samples[mark:]):
                raise SystemExit(75)
            online.save_arrays(OUT,dict(begin_ns=val[:,:,0],setup_before_search_ns=val[:,:,1],
                               ivf_search_ns=val[:,:,2],cold_plan_after_search_ns=val[:,:,3],
                               peak_gib=peak/(1<<30),gpu_checks=len(m.samples)-mark))
            print("phase medians us",np.median(val,axis=(0,1))/1000,flush=True)
    finally:
        m.finish()


if __name__=="__main__":main()

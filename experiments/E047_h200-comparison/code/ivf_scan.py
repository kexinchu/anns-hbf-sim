"""Native 30M IVF DP4A short scan, two passes (plain, instrumented)."""
import json,sys,subprocess
from pathlib import Path
from time import perf_counter_ns as tick
import numpy as np
import cupy as cp
from bench import Bench
from spill import Spill
ROOT=Path(__file__).resolve().parents[3]
Q=1024
HOT=6_500_000
RAW=7_500_000
def mem():
    cp.cuda.runtime.deviceSynchronize()
    f,t=cp.cuda.runtime.memGetInfo()
    return t-f
def main(raw,profile):
    z=np.load('build/tier-frontier/ivf/30m.p350.w256.n1024.npz')
    pages,cuts=z['pages'],z['offsets']
    old=np.load('experiments/E029_ivf-device-pages/results/gpu-002/raw/outputs.npz')
    short=old['short_ids'][:1024].copy()
    ep=Spill(30)
    del ep.stage,ep.buf,ep.host
    ep.gq=cp.empty((256,512),'f4')
    cp.get_default_memory_pool().free_all_blocks()
    print('after index',mem(),flush=True)
    def search(i,b):
        return Bench.search(ep,i+256,b,350,512)[0]
    if not profile:
        unresolved={}
        for i in range(256):
            sl=slice(4*i,4*i+4)
            want=pages[cuts[3*i]:cuts[3*i+1]]
            for attempt in range(65):
                h=short[sl] if attempt==0 else search(4*i,4).get()
                got=np.unique(h[h>=HOT]//8+RAW)
                if np.array_equal(got,want):
                    short[sl]=h
                    break
            else:
                unresolved[i]=[np.setdiff1d(want,got).size,np.setdiff1d(got,want).size]
        print('unresolved short',unresolved,flush=True)
        np.save(raw/'short.npy',short)
        (raw/'short.json').write_text(json.dumps(unresolved))
    results=[]
    # No landing buffer is live during an isolated scan. Reserved native scratch is billed in full.
    for b in [1,2,4,8,16,32,64,128,256]:
        try:
            for i in range(3):search(i*b,b)
            cp.cuda.runtime.deviceSynchronize()
            t=[]
            reps=1 if profile else 3
            batches=min(16,Q//b)
            for rep in range(reps):
                for k in np.linspace(0,Q//b-1,batches,dtype=int):
                    i=int(k*b)
                    if profile:cp.cuda.nvtx.RangePush(f'ivf.{b}.short.{i}')
                    t0=tick()
                    p=search(i,b)
                    cp.cuda.runtime.deviceSynchronize()
                    elapsed=(tick()-t0)/1000
                    if profile:cp.cuda.nvtx.RangePop()
                    t.append(elapsed)
                    del p
            results.append(dict(b=b,wall_us=t,shared_raw=mem(),cupy_pool=cp.get_default_memory_pool().total_bytes(),cupy_used=cp.get_default_memory_pool().used_bytes()))
            print('scan',b,'us',np.median(t),'us/query',np.median(t)/b,'occupied',mem(),flush=True)
        except (RuntimeError,MemoryError) as e:
            print('native batch limit',b,repr(e),flush=True)
            break
    (raw/('profile-scan.json' if profile else 'scan.json')).write_text(json.dumps(results,indent=1))
if __name__=='__main__':main(Path(sys.argv[1]),len(sys.argv)>2)

"""Pair the unchanged epilogue, the pool producer alone, and its actual CPU consumer."""
import fcntl
import itertools
import json
import os
from pathlib import Path
from time import perf_counter_ns
import cupy as cp
import numpy as np
from kernel_bank import NativeBank,OUT
from run import check
from spill import Spill
from cube_scale.stages import Monitor

def run():
    mon=Monitor();mon.wait_idle()
    try:
        n=NativeBank();cores=sorted(os.sched_getaffinity(0))
        if len(cores)>=4:os.sched_setaffinity(0,cores[:2])
        b=Spill(30,library=n.library);qg=cp.asarray(b.q[256:]);ids=cp.empty((4,512),'i8');sc=cp.empty((4,512),'f4')
        def case(name,row):
            q=qg[row*4:row*4+4]
            start=perf_counter_ns();n.begin(name);dispatch=perf_counter_ns()
            check(b.lib,b.lib.ivf_search(b.handle,480,4,512,q.data.ptr,ids.data.ptr,sc.data.ptr));cp.cuda.Stream.null.synchronize()
            done=perf_counter_ns();n.end()
            stop=max(done,int(n.stages['bank']['done'].max())) if name=='bank' else done
            return np.array([dispatch-start,done-start,stop-start])*1e-3
        for i in range(8):
            for name in ('legacy','producer','bank'):case(name,i)
        data=np.zeros((6,256,3,3),'f8')
        modes=('legacy','producer','bank');orders=list(itertools.permutations(range(3)))
        start=perf_counter_ns()
        for r in range(6):
            for row in np.random.default_rng(78021+r).permutation(256):
                for k in orders[(row+r)%6]:data[r,row,k]=case(modes[k],row)
            if any(t>=start and v for t,v in mon.samples):n.close();return 75
        b.memory()
        raw=OUT/'producer_cost.npz'
        np.savez_compressed(raw,stage_us=data,fields=('setup','scan_done','controller_done'),modes=modes)
        result={'batch':4,'queries':1024,'orders_per_query':6,'peak_gib':b.peak/2**30,
                'absolute_us':{m:np.mean(data[:,:,k],axis=(0,1)).tolist() for k,m in enumerate(modes)},'deltas':{}}
        rng=np.random.default_rng(31655)
        for label,x,y in [('pool_minus_legacy',1,0),('bank_minus_pool',2,1),('bank_minus_legacy',2,0)]:
            d=data[:,:,x]-data[:,:,y];grouped=d.mean(axis=0);boot=grouped[rng.integers(256,size=(4000,256))].mean(axis=1)
            result['deltas'][label]={'mean_us':grouped.mean(axis=0).tolist(),'row_bootstrap_95_us':np.percentile(boot,[2.5,97.5],axis=0).tolist(),'sweep_mean_controller_us':d[:,:,2].mean(axis=1).tolist()}
        (OUT/'producer_cost.json').write_text(json.dumps(result,indent=2)+'\n')
        n.close();print(result,flush=True);return 0
    finally:mon.finish()

if __name__=='__main__':
    with Path('build/laion-ivf/scale/data/30m.gpu.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);raise SystemExit(run())

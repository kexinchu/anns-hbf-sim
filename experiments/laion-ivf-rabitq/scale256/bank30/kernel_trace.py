"""Collect actual per-bank candidate visibility/credits and wall-clock CPU selection times."""
import argparse
import ctypes as C
import fcntl
import json
from pathlib import Path
import os
import sys
from time import perf_counter_ns
import cupy as cp
import numpy as np
from kernel_bank import NativeBank,OUT
from run import native,check
from stream30.prefix import CompactIndex
from spill import Spill
from cube_scale.stages import Monitor

def run(o):
    qfile=Path('build/laion-ivf/graph-v1/query.npy')
    queries=np.load(qfile)[:o.rows*4]
    n=NativeBank(small=o.compact)
    cores=sorted(os.sched_getaffinity(0))
    if len(cores)>=4:os.sched_setaffinity(0,cores[:2])
    if o.compact:
        path=Path('/tmp')/f'bank-smoke-{os.getpid()}.bin'
        idx=CompactIndex(Path('build/laion-ivf/scale/data/30m.short.bin'))
        idx.write(path,queries)
        lib=native(n.library);handle=C.c_void_p()
        check(lib,lib.ivf_open(bytes(path),0,C.byref(handle)))
        base=None
    else:
        base=Spill(30,library=n.library);lib=base.lib;handle=base.handle
    gpu=cp.asarray(queries)
    ids=cp.empty((4,512),'i8');dist=cp.empty((4,512),'f4')
    def case(mode,row):
        gq=gpu[row*4:row*4+4]
        start=perf_counter_ns()
        n.begin(mode)
        called=perf_counter_ns()
        check(lib,lib.ivf_search(handle,480,4,512,gq.data.ptr,ids.data.ptr,dist.data.ptr))
        cp.cuda.Stream.null.synchronize()
        gpu_done=perf_counter_ns()
        out=n.end()
        return start,called,gpu_done,out
    for step in range(4):
        for mode in ('legacy','score','bank','trace'):case(mode,step%o.rows)
    modes=('legacy','score','bank','trace')
    monitor=Monitor()
    t0=perf_counter_ns()
    results={}
    measured={k:np.zeros((o.rows,len(modes)),'i8') for k in ('gpu_ns','begin_ns','worker_done_ns')}
    for arm in ('delta','score','bank','pool','legacy','standalone_score','standalone_bank'):
        results[arm]=[]
    stats=[];stage_times=[];pool_q=[];credit_q=[];stage_order=[]; all_ids={k:[] for k in modes};all_scores={k:[] for k in modes}
    frozen=np.load('build/laion-ivf/strict256/30m.p480.k512.short.npy')[256:]
    for row in range(o.rows):
        if row%16==0:n.original.calibrate_clock()
        # Cyclically rotate the four real runs to avoid a fixed arm always entering first.
        for j in range(4):
            idx=(row+j)%4; mode=modes[idx]
            start,called,gpu_done,out=case(mode,row)
            measured['begin_ns'][row,idx]=called-start;measured['gpu_ns'][row,idx]=gpu_done-start
            all_ids[mode].append(ids.get());all_scores[mode].append(dist.get())
            if mode=='legacy':
                pg,t=out; results['legacy'].append((pg,t-start,np.zeros(len(pg),'i4'),np.zeros(len(pg),'f4')))
                measured['worker_done_ns'][row,idx]=0
            elif mode in ('bank','score'):
                a=out[mode];results['standalone_'+mode].append((a['page'],a['ready'].astype('i8')-start,a['group'],np.zeros(len(a),'f4')))
                measured['worker_done_ns'][row,idx]=int(n.stages[mode]['done'].max())-start
            else:
                # All matched decisions refer to the exact same observed pool, credits and GPU run.
                credit_q.append((n.credit_slots//512).astype('i4'))
                stage_order.append(np.stack([n.stages[m]['group'].copy() for m in ('score','bank')]))
                chosen=n.credit;ts=chosen['ready_ns'].astype('i8')+n.original.offset_ns-start
                results['delta'].append((chosen['page'],ts,chosen['pid']>>30,chosen['score']))
                end_worker=0;per_stage=[]
                for m in ('score','bank'):
                    a=out[m]
                    results[m].append((a['page'],a['ready'].astype('i8')-start,a['group'],np.zeros(len(a),'f4')))
                    last=int(n.stages[m]['done'].max());end_worker=max(end_worker,last)
                    st=n.stages[m].copy()
                    per_stage.append(np.column_stack((st['ready'].astype('i8')-start,st['done'].astype('i8')-start,st['cap'],st['pool'])))
                    np.testing.assert_array_equal(np.bincount(a['group'].astype('i4'),minlength=4),
                                                  np.bincount((chosen['pid']>>30).astype('i4'),minlength=4))
                measured['worker_done_ns'][row,idx]=end_worker-start
                stats.append(per_stage)
                ready=n.waves['ready_ns'].astype('i8')+n.original.offset_ns-start
                stage_times.append(ready)
                group=np.repeat(np.arange(4,dtype='i4'),1920)
                pool=n.ring[2048:9728];valid=pool['page']!=0
                pool_q.append(pool['epoch'][valid].astype('i4'))
                results['pool'].append((pool['page'][valid],ready[group[valid]],group[valid],pool['score'][valid]))
        if not o.compact and any(t>=t0 and other for t,other in monitor.samples):
            monitor.finish();n.close();return 75
    monitor.finish()
    blob=dict(**measured,mode_names=modes,gate=n.original.gate,stage_reveal_ns=stage_times,
              pool_q=np.concatenate(pool_q),delta_q=np.concatenate(credit_q),selector_stage_group=stage_order,
              selector_stages_ns=stats,clock_bound_ns=n.original.clock_width_ns)
    for m in modes:
        blob[m+'_short_ids']=np.concatenate(all_ids[m]);blob[m+'_short_scores']=np.concatenate(all_scores[m])
    for name, chunks in results.items():
        blob[name+'_page_offsets']=np.r_[0,np.cumsum([len(row[0]) for row in chunks])].astype('i8')
        for j,field in enumerate(('page_ids','release_ns','group','score')):
            blob[name+'_'+field]=np.concatenate([r[j] for r in chunks])
    base_ids=blob['legacy_short_ids']
    def hits(a,b):return np.array([len(np.intersect1d(x,y)) for x,y in zip(a,b)])
    checkrow={}
    for mode in modes:
        got=blob[mode+'_short_ids'];s=blob[mode+'_short_scores']
        h=hits(base_ids,got)
        checkrow[mode]={'min_common':int(h.min()),'full_512_queries':int((h==512).sum()),
          'max_abs_score_error':float(np.max(np.abs(np.sort(s)-np.sort(blob['legacy_short_scores']))))}
    assert all(x['max_abs_score_error']==0 for x in checkrow.values()),checkrow
    assert all(x['min_common']>=500 or x['max_abs_score_error']==0 for x in checkrow.values())
    if base:
        base.memory();peak=base.peak/2**30
    else:peak=None
    name='compact' if o.compact else 'trace'
    temp=OUT/(name+'.tmp.npz')
    np.savez_compressed(temp,**blob)
    temp.replace(OUT/(name+'.npz'))
    summary=dict(rows=o.rows,peak_gib=peak,short_parity=checkrow,production_gate=n.original.gate,
                 legacy_vs_frozen_min_common=int(hits(base_ids,frozen[:len(base_ids)]).min()),
                 median_scan_us=dict(zip(modes,np.median(blob['gpu_ns'],axis=0)*1e-3)),
                 gpu_mean_us=dict(zip(modes,blob['gpu_ns'].mean(axis=0)*1e-3)),
                 median_worker_us=dict(zip(modes,np.median(blob['worker_done_ns'],axis=0)*1e-3)))
    (OUT/(name+'.json')).write_text(json.dumps(summary,indent=2)+'\n')
    print(summary,flush=True)
    if o.compact:lib.ivf_close(handle);path.unlink()
    n.close()
    return 0

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--rows',type=int,default=256);p.add_argument('--compact',action='store_true');o=p.parse_args()
    with Path('build/laion-ivf/scale/data/30m.gpu.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not o.compact:
            mon=Monitor();mon.wait_idle();mon.finish()
        sys.exit(run(o))

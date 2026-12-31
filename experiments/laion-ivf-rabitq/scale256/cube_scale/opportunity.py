"""Counterfactual supply experiment at each best natural-pipeline operating point.

'All addresses' retains exactly the physical requests, even repeated pages, and
the total GPU/software time. Each admitted batch reveals every address before
compute, performs reads independently of this work, and releases its slot only
once both finish. This grants perfect knowledge of feedback outcomes.
"""
import csv
import ctypes as C
import subprocess
from statistics import mean

import numpy as np

import cube
from sweep import arrivals, SEEDS, CONF_SECONDS, save_csv


def oracle_lib():
    so=cube.BUILD/'oracle.so'
    src=cube.HERE/'oracle.cc'
    if not so.exists() or max(p.stat().st_mtime_ns for p in [src,cube.HERE/'cube.cpp'])>so.stat().st_mtime_ns:
        subprocess.run(['c++','-std=c++17','-O3','-shared','-fPIC','-Wall','-Wextra','-Werror',str(src),'-o',str(so)],check=True)
    dll=C.CDLL(str(so.resolve()))
    dll.cube_oracle.argtypes=[C.c_void_p,C.c_int,C.c_int,C.c_void_p,C.c_void_p,C.c_int64,C.c_void_p,C.c_void_p]
    dll.cube_oracle.restype=C.c_int
    return dll


def pack_all(d):
    # Preserve physical page order and repetitions, including separate sense
    # operations on the same page on different waves.
    chunks=[]
    sizes=[]
    for offsets in d['wave_offsets']:
        pages=np.concatenate([d['pages'][lo:hi] for lo,hi in offsets])
        chunks.append(pages); sizes.append(len(pages))
    ends=np.cumsum(sizes)
    off=np.stack((np.r_[0,ends[:-1]],ends),axis=1)[:,None,:]
    gpu=np.column_stack((d['compute_ms'],np.zeros(len(ends))))
    result=cube.prepare(dict(wave_offsets=off,pages=np.concatenate(chunks),gpu_ms=gpu,kinds=np.array([1])))
    np.testing.assert_array_equal(result['counts'][:,0],d['counts'].sum(axis=1))
    return result


def oracle(d,arr,rows,w,dll):
    ticks=np.ascontiguousarray(np.rint(arr[:,-1]*cube.TICKS_MS),dtype='i8')
    rows=np.ascontiguousarray(rows,dtype='i4')
    done=np.empty_like(ticks)
    stats=np.empty(4,dtype='f8')
    cut=len(rows)//5
    start=ticks[cut-1] if cut else 0
    rc=dll.cube_oracle(d.handle,len(rows),w,ticks.ctypes.data,rows.ctypes.data,int(start),done.ctypes.data,stats.ctypes.data)
    assert rc==0 and (done>=ticks).all()
    if w==1:
        work=np.rint(np.maximum(d['compute_ms'][rows],d['media_ms'][rows,0])*cube.TICKS_MS).astype('i8')
        sums=np.cumsum(work)
        ref=sums+np.maximum.accumulate(ticks-np.r_[0,sums[:-1]])
        np.testing.assert_array_equal(done,ref)
    elapsed=done.max()-start
    lat=done[cut:,None]/cube.TICKS_MS-arr[cut:]
    return dict(completed_qps=lat.size*1000*cube.TICKS_MS/elapsed,mean_ms=lat.mean(),
                passed=bool(max(lat.mean(),lat[len(lat)//2:].mean())<=10 and (ticks[-1]-start)/elapsed>=.975 and max(stats[1:3])<elapsed),
                p99_ms=np.percentile(lat,99),gpu_busy=stats[1]/elapsed,media_busy=stats[2]/elapsed,
                gpu_media_overlap=stats[3]/elapsed,tier_GBps=stats[0]*4096*3/elapsed)


def check_oracle(dll):
    rng=np.random.default_rng(713)
    starts=np.array([0,28000,35000])
    raw=dict(wave_offsets=np.stack((starts[:-1],starts[1:]),axis=1)[:,None,:],
             pages=rng.integers(0,50000,size=starts[-1],dtype='i4'), kinds=np.array([1]))
    stamps=np.arange(16)[:,None]*.004+.001
    indices=np.arange(len(stamps))%2
    # With one slot an independent max-plus solution exists; when the GPU takes
    # no time, simultaneous one-wave reading must match the normal controller.
    serial=cube.prepare(dict(raw,gpu_ms=np.array([[.02,0.],[.32,0.]])))
    oracle(serial,stamps,indices,1,dll)
    media_only=cube.prepare(dict(raw,gpu_ms=np.zeros((2,2))))
    ref=cube.run(media_only,stamps,indices,2,'natural')
    actual=oracle(media_only,stamps,indices,2,dll)
    for key,value in actual.items():
        np.testing.assert_allclose(ref[key],value,atol=1e-10,rtol=1e-12,err_msg=key)


def main():
    dll=oracle_lib()
    check_oracle(dll)
    rows=[]
    with (cube.BUILD/'zero_limit.csv').open() as f:
        upper={(int(x['size_m']),x['design'],int(x['b'])):x for x in csv.DictReader(f)}
    for win in csv.DictReader((cube.BUILD/'summary.csv').open()):
        if win['policy']!='natural':continue
        n=int(win['size_m']); design=win['design']; b=int(win['b']);w=int(win['workers']);rate=int(win['offered_qps'])
        with np.load(cube.BUILD/'stages'/f'{n}m.{design}.b{b}.npz') as f:
            d=cube.prepare(dict(f))
        all_pages=pack_all(d)
        max_offer=int(upper[n,design,b]['offered_qps'])
        at_upper=[]
        for seed in SEEDS:
            stamps,indices=arrivals(b,max_offer,seed,CONF_SECONDS)
            at_upper.append(oracle(all_pages,stamps,indices,w,dll))
        oracle_upper_pass=all(x['passed'] for x in at_upper)
        fields='completed_qps mean_ms p99_ms gpu_busy media_busy gpu_media_overlap tier_GBps'.split()
        for scenario in ['actual','all_addresses_at_admission','zero_media']:
            samples=[]
            for seed in SEEDS:
                stamps,indices=arrivals(b,rate,seed,CONF_SECONDS)
                if scenario=='all_addresses_at_admission':
                    x=oracle(all_pages,stamps,indices,w,dll)
                else:
                    x=cube.run(d,stamps,indices,w,'natural' if scenario=='actual' else 'zero',details=False)
                samples.append(x)
            rows.append(dict(size_m=n,design=design,b=b,workers=w,offered_qps=rate,scenario=scenario,
                             **{f:mean(x[f] for x in samples) for f in fields},
                             zero_media_grid_offered_qps_at_this_batch=max_offer,
                             allready_pass_at_zero_media_grid_max=oracle_upper_pass,
                             allready_completed_qps_at_zero_media_grid_max=mean(x['completed_qps'] for x in at_upper),
                             allready_mean_ms_at_zero_media_grid_max=mean(x['mean_ms'] for x in at_upper),
                             avg_pages_per_batch=all_pages['counts'].mean(),
                             sequential_wave_media_us_per_batch=d['media_ms'].sum(axis=1).mean()*1000,
                             allready_media_us_per_batch=all_pages['media_ms'].mean()*1000,
                             allready_isolated_active_GBps=all_pages['counts'].sum()*4096/(1e6*all_pages['media_ms'].sum()),
                             actual_isolated_active_GBps=d['counts'].sum()*4096/(1e6*d['media_ms'].sum())))
        print(n,design,b,w,rate,[round(r['mean_ms'],4) for r in rows[-3:]],flush=True)
    save_csv(cube.BUILD/'opportunity.csv',rows)


if __name__=='__main__':
    main()

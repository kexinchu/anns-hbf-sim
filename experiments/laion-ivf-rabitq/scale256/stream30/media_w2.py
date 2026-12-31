"""Two-slot companion sweep. Every reported physical point uses the global page scheduler."""
import argparse
import ctypes as C
from functools import lru_cache
import csv
import subprocess
from time import perf_counter

import numpy as np

import media
import workload
from experiment import arrivals, physical_trial, average, write_table, SEEDS

DEST=media.BUILD


@lru_cache(None)
def driver():
    src=media.HERE/'media_w2.cpp';so=DEST/'w2.so'
    if not so.exists() or src.stat().st_mtime_ns>so.stat().st_mtime_ns:
        subprocess.run(['c++','-O3','-std=c++17','-Wall','-Wextra','-Werror','-fPIC','-shared',str(src),'-o',str(so)],check=True)
    f=C.CDLL(str(so.resolve())).separated
    f.argtypes=[C.c_int,C.c_int]+[C.c_void_p]*6
    f.restype=C.c_int
    return f


def per_release(work,spec):
    gpu=work['gpu_ms'];budget=work['budget_pages']
    n,S=gpu.shape; t=media.TICKS_MS
    previous=np.zeros(n,'i8');drain=previous.copy()
    gate=[]; span=[];clean=True
    for s in range(S):
        reveal=previous+np.rint(gpu[:,s]*t).astype('i8')
        d=media.prepare(gpu[:,:s+1],[r[:s+1] for r in work['spec']],[r[:s+1] for r in work['needs']])
        one=media.isolate(d,prefetch=spec,page_budget=budget)
        finish=np.rint(one['service_ms']*t).astype('i8')
        tail=np.rint(one['drain_ms']*t).astype('i8')
        # All potentially waiting work must have gone out by this cut; no capacity
        # clipping or global-credit truncation is permitted in a composable trace.
        clean &= np.all(reveal>=drain) and d.page_union_per_row.max()<=min(20000,budget)
        gate.append(finish-reveal);span.append(tail-reveal)
        previous=finish;drain=tail
    clean &= np.all(gate[-1]==0) and np.all(span[-1]==0)
    arrays=[np.ascontiguousarray(a,dtype='i8') for a in
            (np.rint(gpu*t), np.column_stack(gate), np.column_stack(span))]
    return arrays,clean


def fast(arr,rows,mats):
    n=len(rows);ts=np.ascontiguousarray(np.rint(arr[:,-1]*media.TICKS_MS),dtype='i8')
    out=np.empty(n,'i8')
    collisions=driver()(n,mats[0].shape[1],*(a.ctypes.data for a in (ts,rows,*mats,out)))
    assert collisions>=0 and (out>=ts).all()
    cut=n//5
    lats=out[cut:,None]/media.TICKS_MS-arr[cut:]
    mean=lats.mean();late=lats[len(lats)//2:].mean()
    qps=lats.size*1000*media.TICKS_MS/(out.max()-ts[cut-1])
    actual=lats.size*1000*media.TICKS_MS/(ts[-1]-ts[cut-1])
    return collisions,bool(max(mean,late)<=10 and qps>=.975*actual),mean,late,qps


def run(chunk,mode,step=5):
    b=4;slots=2
    w=workload.load(b,chunk,mode)
    d=media.prepare(w['gpu_ms'],w['spec'],w['needs'])
    data=dict(gpu_ms=w['gpu_ms'],prepared=d)
    spec=mode not in ('monolithic','wait')
    budget=int(w['budget_pages'])
    billed=float(w['peak_gib'])+(max(0,slots*budget*4096-w['stage_reserved_bytes'])+slots*w['slot_metadata_bytes'])/2**30
    assert billed<=7
    start=perf_counter()
    mats,clean=per_release(w,spec)
    base=1000*b/w['gpu_ms'].sum(1).mean()
    grids=[];confirmed={}; n=len(w['gpu_ms'])
    for rate in range(step,int(base*1.08)+step+1,step):
        for seed in SEEDS:
            ts,rows=arrivals(b,rate,seed,n)
            collide,passed,mean,late,qps=fast(ts,rows,mats)
            grids.append(dict(chunk=chunk,policy=mode,slots=slots,seed=seed,offered_qps=rate,
                              physical_exact=bool(clean and not collide),cross_wave_collisions=collide,
                              mean_ms=mean,late_mean_ms=late,completed_qps=qps,passed=passed))
    valid=[rate for rate in set(x['offered_qps'] for x in grids) if all(x['passed'] for x in grids if x['offered_qps']==rate)]
    best_hint=max(valid,default=round(.6*base/step)*step)
    def test(rate):
        if rate not in confirmed:
            out=[physical_trial(data,b,2,spec,budget,rate,s) for s in SEEDS]
            for row in out:
                ref=next((x for x in grids if (x['offered_qps'],x['seed'])==(rate,row['seed'])),None)
                if ref is not None and ref['physical_exact']:
                    for k in ['completed_qps','mean_ms','late_mean_ms']:
                        np.testing.assert_allclose(row[k],ref[k],rtol=2e-10,atol=1e-8,err_msg=k)
            confirmed[rate]=out
        return all(x['passed'] for x in confirmed[rate])
    rate=best_hint
    if test(rate):
        while test(rate+step):rate+=step
    else:
        while rate>step and not test(rate):rate-=step
    for common in (400,600,720):test(common)
    passed=[r for r in confirmed if test(r)]
    selected=max(passed,default=min(confirmed,key=lambda r:max(x['mean_ms'] for x in confirmed[r])))
    head=dict(chunk=chunk,policy=mode,b=b,slots=slots,memory_gib=billed)
    summary=dict(**head,offered_qps=selected,**average(confirmed[selected]),clean_profile=bool(clean),
                 exact_grid_points=sum(x["physical_exact"] for x in grids),grid_points=len(grids))
    evidence=[dict(**head,offered_qps=rate,**average(pair)) for rate,pair in sorted(confirmed.items())]
    name=f'b4.c{chunk}.{mode}.w2'
    write_table(DEST/f'{name}.grid.csv',grids)
    write_table(DEST/f'{name}.summary.csv',[summary])
    write_table(DEST/f'{name}.trials.csv',[dict(**head,**x) for p in confirmed.values() for x in p])
    write_table(DEST/f'{name}.groups.csv',evidence)
    print(mode,chunk,selected,round(summary['completed_qps'],2),round(summary['mean_ms'],3),
          'exact training grids',summary['exact_grid_points'],len(grids),'physical checks',len(confirmed),
          'wall seconds',round(perf_counter()-start,2),flush=True)


def publish():
    for kind,dest in (("summary","w2.csv"),("groups","w2_loads.csv"),("trials","w2_seeds.csv"),
                      ("grid","w2_grid.csv")):
        rows=[]
        for path in sorted(DEST.glob(f"b4.*.w2.{kind}.csv")):
            with path.open() as src:
                rows.extend(csv.DictReader(src))
        assert rows
        write_table(DEST/dest,rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('chunk',type=int,nargs='?');p.add_argument('modes',nargs='*')
    p.add_argument('--step',type=int,default=5)
    p.add_argument('--publish',action='store_true')
    args=p.parse_args()
    if args.publish:publish()
    else:
        if args.chunk is None or not args.modes:p.error('specify chunk and policies')
        for mode in args.modes:run(args.chunk,mode,args.step)

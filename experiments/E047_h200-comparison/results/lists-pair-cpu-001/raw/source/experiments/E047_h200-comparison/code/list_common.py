from list_layout import *
from time import perf_counter_ns as ns
import cupy as cp
I=np.int32
R=67/14.56128
LAYOUT=E/'results/lists-layout-001/raw/layout'
def source(method,B):
    with np.load(LAYOUT/f'{method}_b{B}.npz') as z:return dict(z)
def speed(grid):
    return np.clip((R*24/132)*np.minimum(grid,132)/np.minimum(grid,24),1,R)
def scale(elapsed,grid):
    return np.minimum(elapsed,np.maximum(1.,elapsed/speed(grid)))
def wall0():return ns()
def wall(t):return (ns()-t)/1000.
def duration(a,b):return cp.cuda.get_elapsed_time(a,b)*1000.
def events(n):return tuple(cp.cuda.Event() for _ in range(n))
def peak():
    a,b=cp.cuda.runtime.memGetInfo()
    return b-a
def budget(t,pre,pre_host,scan,scan_host,merge,merge_host,shared,private,**raw):
    pre,pre_host,scan,scan_host,merge,merge_host=map(np.asarray,(pre,pre_host,scan,scan_host,merge,merge_host))
    res={};bat=t['batch'];nr=len(bat);first=np.r_[True,np.diff(bat)!=0];last=np.r_[np.diff(bat)!=0,True]
    for stage in ('pre','overlap','post'):
        for v in ('us','host_us','bytes'):res[stage+'_'+v]=np.zeros(nr)
    res['pre_us'][first]=pre;res['pre_host_us'][first]=pre_host
    res['overlap_us'][~first]=scan[~last];res['overlap_host_us'][~first]=scan_host[~last]
    res['post_us'][last]=scan[last]+merge;res['post_host_us'][last]=scan_host[last]+merge_host
    amount=t['scored_n'].astype('f8')*1040
    res['overlap_bytes'][~first]=amount[~last];res['post_bytes'][last]=amount[last]
    assert all(np.all(np.isfinite(v)&(v>=0.)) for v in res.values())
    assert np.isclose(res['overlap_us'].sum()+res['post_us'].sum(),scan.sum()+merge.sum())
    assert np.isclose(res['overlap_bytes'].sum()+res['post_bytes'].sum(),amount.sum())
    print(str(t['method']),int(t['B']),'7GiB w/o SQ/CQ',round((shared+private)/2**30,4),'route/scan/merge ms',np.round([pre.sum()/1e3,scan.sum()/1e3,merge.sum()/1e3],3),'host ms',round((pre_host.sum()+scan_host.sum()+merge_host.sum())/1e3,3),flush=True)
    return dict(**t,**res,shared_bytes=np.int64(shared),private_bytes=np.int64(private),**raw)
def distance(cold,hot,scored):
    return np.maximum.reduce([np.minimum(hot,cold)/R,cold*250.5/4800,np.asarray(scored)*1040/4800e3])

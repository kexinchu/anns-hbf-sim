"""Replay measured GPU stages and cold physical pages on the 16-channel cube."""
import ctypes as C
from functools import lru_cache
import os
from pathlib import Path
import subprocess

import numpy as np

HERE=Path(__file__).resolve().parent
BUILD=Path("build/cube_scale")
TICKS_MS=3_000_000.
CB=C.CFUNCTYPE(C.c_double,C.c_int,C.c_int,C.c_int,C.c_int)
FLOAT_FIELDS="gpu media dual gpu_media known_area out_area ready_sum".split()
INT_FIELDS="reads codes raws ready_n ready95 ready_max known95 known_max out95 out_max".split()

class Stats(C.Structure):
    _fields_=[(f,C.c_double) for f in FLOAT_FIELDS]+[(f,C.c_int64) for f in INT_FIELDS]

def build():
    BUILD.mkdir(exist_ok=True,parents=True)
    src=HERE/'cube.cpp'
    target=BUILD/'cube.so'
    if not target.exists() or target.stat().st_mtime_ns<src.stat().st_mtime_ns:
        tmp=BUILD/f'cube.{os.getpid()}.so'
        subprocess.run(['c++','-std=c++17','-O3','-Wall','-Wextra','-Werror','-fPIC','-shared',str(src),'-o',str(tmp)],check=True)
        os.replace(tmp,target)
    return target

@lru_cache(None)
def lib():
    l=C.CDLL(str(build().resolve()))
    l.cube_prepare.argtypes=[C.c_int,C.c_int]+[C.c_void_p]*4
    l.cube_prepare.restype=C.c_void_p
    l.cube_destroy.argtypes=[C.c_void_p]
    l.cube_destroy.restype=None
    l.cube_isolate.argtypes=[C.c_void_p,C.c_void_p]
    l.cube_isolate.restype=None
    l.cube_run.argtypes=[C.c_void_p]+[C.c_int]*3+[C.c_void_p]*3+[C.c_int64,C.c_bool,C.c_void_p,C.POINTER(Stats)]
    l.cube_run.restype=C.c_int
    return l

class Trace(dict):
    def __del__(self):
        if getattr(self,'handle',None):
            self.dll.cube_destroy(self.handle)

def prepare(d):
    if isinstance(d,Trace):return d
    d=Trace(d)
    cpu=np.ascontiguousarray(np.rint(d['gpu_ms']*TICKS_MS),dtype='i8')
    nr,w1=cpu.shape
    off=np.ascontiguousarray(d['wave_offsets'],dtype='i8')
    pages=np.ascontiguousarray(d['pages'],dtype='i4')
    kinds=np.ascontiguousarray(d['kinds'],dtype='i4')
    assert off.shape==(nr,w1-1,2) and kinds.shape==(w1-1,)
    assert np.all(np.isin(kinds,[0,1])) and np.all(cpu>=0) and np.all(pages>=0)
    assert np.all(off[:,:,0]>=0) and np.all(off[:,:,0]<=off[:,:,1]) and np.all(off[:,:,1]<=len(pages))
    wavecounts=off[:,:,1]-off[:,:,0]
    # The exporter stores final GPU work in the outermost column for every row.
    # Compact padding after the last real wave while retaining every GPU tick.
    lengths=np.where(wavecounts>0,np.arange(1,w1),0).max(axis=1)
    for row,k in enumerate(lengths):
        if k<w1-1:
            cpu[row,k]=cpu[row,k:].sum()
            cpu[row,k+1:]=0
    d['cpu_ticks'],d['wave_offsets'],d['pages'],d['kinds']=cpu,off,pages,kinds
    d.dll=lib()
    d.handle=d.dll.cube_prepare(nr,w1-1,*(a.ctypes.data for a in (cpu,off,pages,kinds)))
    isolated_ticks=np.empty((nr,w1-1),dtype='i8')
    d.dll.cube_isolate(d.handle,isolated_ticks.ctypes.data)
    d['media_ms']=isolated_ticks/TICKS_MS
    wavecounts=off[:,:,1]-off[:,:,0]
    d['counts']=wavecounts
    d['compute_ms']=cpu.sum(1)/TICKS_MS
    assert np.allclose(d['compute_ms'],d['gpu_ms'].sum(axis=1),atol=w1/TICKS_MS,rtol=0)
    d['isolated_ms']=d['compute_ms']+d['media_ms'].sum(1)
    return d

def isolated(d):
    return prepare(d)['isolated_ms']

def run(d,arrivals_ms,rows,slots,policy,trim=.2,details=True,callback=None):
    """arrivals_ms includes one timestamp per query. callback(slot, group, row, stage) returns ms."""
    d=prepare(d)
    arrivals=np.ascontiguousarray(arrivals_ms,dtype='f8')
    n,b=arrivals.shape
    assert n>=2 and b>=1 and slots>=1 and (policy!='serial' or slots==1)
    assert np.all(np.diff(arrivals.ravel())>=0)
    rows=np.ascontiguousarray(rows,dtype='i4')
    assert rows.shape==(n,) and rows.min()>=0 and rows.max()<len(d['cpu_ticks'])
    ticks=np.ascontiguousarray(np.rint(arrivals[:,-1]*TICKS_MS),dtype='i8')
    cut=max(0,int(n*trim))
    start=ticks[cut-1] if cut else 0
    done=np.empty(n,dtype='i8')
    stats=Stats()
    exceptions=[]
    def safe(slot,group,row,stage):
        try:
            value=float(callback(slot,group,row,stage))
            assert np.isfinite(value) and value>=0
            return value
        except BaseException as e:
            exceptions.append(e)
            return -1.
    fun=CB(safe) if callback is not None else None
    mode={'serial':0,'natural':0,'paired':1,'zero':2}[policy]
    rc=d.dll.cube_run(d.handle,n,slots,mode,ticks.ctypes.data,rows.ctypes.data,done.ctypes.data,int(start),details,fun,C.byref(stats))
    if exceptions:raise exceptions[0]
    if rc:raise RuntimeError(f'cube simulator error {rc}')
    assert (done>=ticks).all() and stats.out_max<=20_000
    t=int(done.max()-start)
    lat=done[cut:,None]/TICKS_MS-arrivals[cut:]
    rate=lat.size*1000*TICKS_MS/max(1,int(ticks[-1]-start))
    qps=lat.size*1000*TICKS_MS/t
    mean=float(lat.mean())
    tail=float(lat[len(lat)//2:].mean())
    # Raw page counters measure completions in the retained time window.
    counts=d['counts'][rows[cut:]].sum(axis=0)/lat.size
    return dict(completed_qps=float(qps),realized_offered_qps=float(rate),mean_ms=mean,
                p99_ms=float(np.percentile(lat,99)),late_mean_ms=tail,
                passed=bool(max(mean,tail)<=10 and qps>=.975*rate and max(stats.gpu,stats.media)<t),
                tier_GBps=stats.reads*4096*3/t,active_GBps=stats.reads*4096*3/max(1.,stats.media),
                useful_GBps=qps*262144/1e9,gpu_busy=stats.gpu/t,media_busy=stats.media/t,
                dual_wall=stats.dual/t,dual_in_media=stats.dual/max(1.,stats.media),gpu_media_overlap=stats.gpu_media/t,
                ready_issue_mean=stats.ready_sum/max(1,stats.ready_n),ready_issue_p95=int(stats.ready95),
                ready_issue_max=int(stats.ready_max),ready_issue_events=int(stats.ready_n),
                known_time_mean=stats.known_area/t,known_time_p95=int(stats.known95),known_max=int(stats.known_max),
                outstanding_mean=stats.out_area/t,outstanding_p95=int(stats.out95),outstanding_max=int(stats.out_max),
                physical_return_pages=int(stats.reads),code_returns=int(stats.codes),raw_returns=int(stats.raws),
                code_pages_per_query=float(counts[d['kinds']==0].sum()),raw_pages_per_query=float(counts[d['kinds']==1].sum()),
                measured_queries=int(lat.size),elapsed_ms=t/TICKS_MS)

"""Shared HBF scheduler for progressive IVF/RaBitQ prefetch. All times are milliseconds."""
import ctypes as C
from functools import lru_cache
import os
from pathlib import Path
import subprocess

import numpy as np

HERE = Path(__file__).resolve().parent
BUILD = Path("build/stream30/media")
TICKS_MS = 3_000_000
COLD = 7_500_000
CB = C.CFUNCTYPE(C.c_double, C.c_int, C.c_int, C.c_int, C.c_int)
COUNTERS = ("spec_issued", "spec_waste", "need_cached", "need_inflight", "need_miss",
            "queued_cancelled", "demand_issued")


class Stats(C.Structure):
    _fields_ = [(i, C.c_double) for i in ("gpu", "media", "overlap", "out_area")] + [
        (i, C.c_int64) for i in ("returns", "max_out", "peak_buffer", "max_slot")] + [
        ("counts", C.c_int64*(len(COUNTERS)*2))]


@lru_cache(None)
def lib():
    BUILD.mkdir(exist_ok=True, parents=True)
    src,so = HERE/"media.cpp",BUILD/"physical.so"
    if not so.exists() or src.stat().st_mtime_ns > so.stat().st_mtime_ns:
        tmp = BUILD/f"physical.{os.getpid()}.so"
        subprocess.run(["c++","-std=c++17","-O3","-Wall","-Wextra","-Werror","-shared","-fPIC",
                        str(src),"-o",str(tmp)],check=True)
        os.replace(tmp,so)
    dll = C.CDLL(str(so.resolve()))
    dll.build_trace.argtypes = [C.c_int,C.c_int]+[C.c_void_p]*7
    dll.build_trace.restype = C.c_void_p
    dll.set_incremental_prefetch.argtypes = [C.c_void_p]
    dll.set_incremental_prefetch.restype = None
    dll.run_trace.argtypes = [C.c_void_p,C.c_int,C.c_int,C.c_void_p,C.c_void_p,C.c_int,C.c_int64,
                              C.c_int,C.c_bool,C.c_void_p,C.c_void_p,C.POINTER(Stats),C.c_void_p]
    dll.run_trace.restype = C.c_int
    dll.run_trace_detail.argtypes = dll.run_trace.argtypes + [C.c_void_p]
    dll.run_trace_detail.restype = C.c_int
    dll.free_trace.argtypes = [C.c_void_p]
    dll.free_trace.restype = None
    return dll


class Trace:
    def __del__(self):
        if getattr(self,"handle",None):
            self.dll.free_trace(self.handle)


def pack_rows(rows,n,s,required):
    off = np.zeros((n,s,2),dtype="i8")
    buffers = []
    for i in range(n):
        assert len(rows[i]) == s
        for j,value in enumerate(rows[i]):
            if value is None and not required:
                off[i,j] = -1
                continue
            pages = np.asarray(value if value is not None else [],dtype="i4")
            assert pages.ndim == 1 and np.all(pages >= 0)
            assert len(np.unique(pages)) == len(pages), "expected unique physical pages per release"
            buffers.append(pages)
            off[i,j,1] = len(pages)
    sizes = off[:,:,1].clip(min=0)
    ends = np.cumsum(sizes).reshape(n,s)
    off[:,:,0] = np.where(off[:,:,0] < 0,-1,ends-sizes)
    off[:,:,1] = np.where(off[:,:,0] < 0,-1,ends)
    flat = np.concatenate(buffers) if buffers else np.zeros(0,"i4")
    return flat,off


def prepare(gpu_ms,spec,needs,*,incremental=False):
    """Each reveal follows its GPU segment. A snapshot replaces queued speculative addresses.

    With incremental=True, each reveal appends newly discovered pages; duplicates across
    reveals are coalesced and an empty wave retains queued hints. In either mode,
    None carries forward earlier speculation. Required pages are completion barriers. The
    dedicated speculative cache persists until this query completes. A job never coalesces
    physical pages with other jobs. Lower page numbers are raw; >=7,500,000 are cold codes.
    """
    gpu_ms = np.asarray(gpu_ms,dtype="f8")
    n,s = gpu_ms.shape
    assert s>0 and 0 < n == len(spec) == len(needs)
    spec_pages,so = pack_rows(spec,n,s,False)
    demand,no = pack_rows(needs,n,s,True)
    physical=[];end=[0]
    for i in range(n):
        nonempty = so[i,so[i,:,0]>=0]
        a,b = (nonempty[0,0],nonempty[-1,1]) if len(nonempty) else (0,0)
        c,d = no[i,0,0],no[i,-1,1]
        unique = np.union1d(spec_pages[a:b],demand[c:d])
        spec_pages[a:b] = np.searchsorted(unique,spec_pages[a:b])
        demand[c:d] = np.searchsorted(unique,demand[c:d])
        physical.append(unique)
        end.append(end[-1]+len(unique))
    flat = np.concatenate(physical)
    off = np.asarray(end,dtype="i8")
    return packed_trace(gpu_ms,flat,off,spec_pages,so,demand,no,incremental)


def packed_trace(gpu_ms,flat,off,spec_pages,so,demand,no,incremental=False):
    """Construct the same trace directly from packed per-row addresses and [begin,end) spans.

    flat[off[i]:off[i+1]] gives row i's physical page table; spec_pages and demand
    contain *local indices* into that table. Negative spec offsets mean no publication.
    """
    data=Trace()
    data.gpu_ms=np.ascontiguousarray(gpu_ms,dtype="f8")
    assert data.gpu_ms.ndim==2 and np.all(np.isfinite(data.gpu_ms)) and np.all(data.gpu_ms>=0)
    n,s=data.gpu_ms.shape
    assert n>0 and s>0
    gpu=np.ascontiguousarray(np.rint(data.gpu_ms*TICKS_MS),dtype="i8")
    flat=np.ascontiguousarray(flat,dtype="i4")
    off=np.ascontiguousarray(off,dtype="i8")
    assert flat.ndim==1 and off.shape==(n+1,) and off[0]==0 and off[-1]==len(flat)
    assert np.all(np.diff(off)>=0) and np.all(flat>=0)
    data.page_union_per_row=np.diff(off)
    spec_pages=np.ascontiguousarray(spec_pages,dtype="i4")
    so=np.ascontiguousarray(so,dtype="i8")
    demand=np.ascontiguousarray(demand,dtype="i4")
    no=np.ascontiguousarray(no,dtype="i8")
    for pages,spans,sparse in ((spec_pages,so,True),(demand,no,False)):
        assert pages.ndim==1 and spans.shape==(n,s,2)
        begin,end=spans[:,:,0],spans[:,:,1]
        valid=(begin>=0) & (end>=begin) & (end<=len(pages))
        assert np.all(valid | ((begin==-1) & (end==-1) & sparse))
        # A malformed local page index would be an out-of-bounds access in C++.
        for i,row_spans in enumerate(spans):
            active=row_spans[row_spans[:,1]>row_spans[:,0]]
            if len(active):
                assert np.all(active[1:,0]>=active[:-1,1])
                local=pages[active[0,0]:active[-1,1]]
                assert local.min()>=0 and local.max()<data.page_union_per_row[i]
    arrays = (gpu,flat,off,spec_pages,so,demand,no)
    data.single = {}
    data.dll = lib()
    data.handle = data.dll.build_trace(n,s,*(a.ctypes.data for a in arrays))
    if incremental:
        data.dll.set_incremental_prefetch(data.handle)
    return data


def _call(d,arrivals,rows,slots,cut,start,cap,prefetch,cb,groups=None):
    done=np.empty(len(rows),"i8");drain=done.copy()
    st=Stats()
    errors=[]
    def guarded(slot,group,row,stage):
        try:
            took=float(cb(slot,group,row,stage))
            assert np.isfinite(took) and took>=0
            return took
        except BaseException as err:
            errors.append(err)
            return -1.
    fun=CB(guarded) if cb is not None else None
    args=(d.handle,len(rows),slots,arrivals.ctypes.data,rows.ctypes.data,cut,start,
          cap,prefetch,done.ctypes.data,drain.ctypes.data,C.byref(st),fun)
    rc=d.dll.run_trace(*args) if groups is None else d.dll.run_trace_detail(*args,groups.ctypes.data)
    if errors:raise errors[0]
    if rc:raise RuntimeError("invalid HBF scheduler state")
    assert np.all(done>=arrivals) and np.all(drain>=done)
    return done,drain,st


def isolate(data,prefetch=True,page_budget=2**30):
    """Exact per-row elapsed service/drain. Isolated service composes at W=1 if all tails retire."""
    key = (bool(prefetch),int(page_budget))
    if key not in data.single:
        service=[]; tail=[]; metrics=[]
        arr=np.array([0],"i8")
        for i in range(len(data.gpu_ms)):
            done,drain,st=_call(data,arr,np.array([i],"i4"),1,0,0,page_budget,prefetch,None)
            service.append(done[0]);tail.append(drain[0]);metrics.append(st)
        data.single[key]=(np.array(service),np.array(tail),metrics)
    service,tail,_ = data.single[key]
    return dict(service_ms=service/TICKS_MS,drain_ms=tail/TICKS_MS,
                no_tail=np.array_equal(service,tail))


def _compose_single(data,ticks,rows,cut,start,cap,spec):
    isolate(data,spec,cap)
    work,tail,samples=data.single[bool(spec),int(cap)]
    if not np.array_equal(work,tail):
        return None
    accumulated=np.cumsum(work[rows])
    done=accumulated+np.maximum.accumulate(ticks-np.r_[0,accumulated[:-1]])
    begin=done-work[rows]
    # At most one service interval straddles the 20% cut. Re-simulate that
    # interval with the original sense/link events clipped to the exact tick.
    first=np.searchsorted(done,start,side="right")
    partial=None
    if first < len(rows) and begin[first]<start:
        _,_,partial=_call(data,np.array([0],"i8"),rows[first:first+1],1,0,
                          int(start-begin[first]),cap,spec,None)
        first+=1
    whole=np.bincount(rows[first:],minlength=len(samples))
    retained=np.bincount(rows[cut:],minlength=len(samples))
    st=Stats()
    for name in ("gpu","media","overlap","out_area","returns"):
        values=np.array([getattr(s,name) for s in samples])
        value=(whole@values).item()
        if partial is not None:value+=getattr(partial,name)
        setattr(st,name,value)
    st.max_out=max([s.max_out for i,s in enumerate(samples) if whole[i]]+
                   [partial.max_out if partial else 0])
    seen=np.unique(rows)
    st.peak_buffer=max(samples[i].peak_buffer for i in seen)
    st.max_slot=max(samples[i].max_slot for i in seen)
    for k in range(2*len(COUNTERS)):
        st.counts[k]=retained@np.array([s.counts[k] for s in samples],dtype="i8")
    return done,done,st


def run(data,arrivals_ms,rows,slots,prefetch=True,trim=.2,callback=None,page_budget=2**30,fast=True,
        per_group=False):
    """Optionally return per-input-group issue counters and demand-gate stalls by page kind.

    A kind's stall spans demand revelation through the last required return of that kind.
    Concurrent demands of both kinds can accumulate overlapping waits at a mixed gate.
    """
    arrivals=np.ascontiguousarray(arrivals_ms,dtype="f8")
    rows=np.ascontiguousarray(rows,dtype="i4")
    assert arrivals.ndim==2 and arrivals.shape[1]>0 and len(rows)==len(arrivals)>0
    assert np.all(np.diff(arrivals.ravel())>=0) and arrivals.min()>=0
    assert rows.min()>=0 and rows.max()<len(data.gpu_ms)
    assert slots>=1 and 0<=page_budget<2**31 and 0<=trim<1
    ticks=np.ascontiguousarray(np.rint(arrivals[:,-1]*TICKS_MS),dtype="i8")
    cut=int(len(rows)*trim)
    start=int(ticks[cut-1]) if cut else 0
    result=None
    groups=np.zeros((len(rows),2+2*len(COUNTERS)),dtype="i8") if per_group else None
    if fast and slots==1 and callback is None and not per_group:
        result=_compose_single(data,ticks,rows,cut,start,page_budget,prefetch)
    if result is None:
        result=_call(data,ticks,rows,slots,cut,start,page_budget,prefetch,callback,groups)
    done,drain,st=result
    wall=int(done.max()-start)
    assert wall>0 and st.max_out<=20000 and st.overlap<=min(st.gpu,st.media)
    latency=done[cut:,None]/TICKS_MS-arrivals[cut:]
    qps=latency.size*TICKS_MS*1000/wall
    rate=latency.size*TICKS_MS*1000/max(1,int(ticks[-1]-start))
    mean=float(latency.mean());late=float(latency[len(latency)//2:].mean())
    result=dict(completed_qps=qps,realized_offered_qps=rate,mean_ms=mean,late_mean_ms=late,
                p99_ms=float(np.percentile(latency,99)),passed=bool(max(mean,late)<=10 and qps>=.975*rate and st.gpu<wall),
                tier_GBps=st.returns*4096*3/wall,active_GBps=st.returns*4096*3/max(1,st.media),
                gpu_busy=st.gpu/wall,media_busy=st.media/wall,gpu_media_overlap=st.overlap/wall,
                outstanding_mean=st.out_area/wall,outstanding_max=st.max_out,buffer_peak_pages=st.peak_buffer,
                slot_peak_pages=st.max_slot,measured_queries=latency.size,physical_return_pages=st.returns,
                elapsed_ms=wall/TICKS_MS,done_ms=done/TICKS_MS,drain_ms=drain/TICKS_MS)
    if per_group:
        result["groups"]={}
    for k,kind in enumerate(("cold","raw")):
        if per_group:
            result["groups"][kind+"_stall_ms"]=groups[:,k]/TICKS_MS
        for c,metric in enumerate(COUNTERS):
            result[kind+"_"+metric]=st.counts[k*len(COUNTERS)+c]
            if per_group:
                result["groups"][kind+"_"+metric]=groups[:,2+k*len(COUNTERS)+c]
    return result

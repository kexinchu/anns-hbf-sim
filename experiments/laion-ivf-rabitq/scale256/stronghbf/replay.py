"""Replay 30M query traces with one GPU/software executor and one rolling HBF controller."""
import argparse
import csv
import ctypes as C
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from statistics import mean

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = Path("build/stronghbf")
FIG = HERE.parent / "figure"
BATCHES = (1, 2, 4, 8, 16)
DEPTHS = (8, 16, 32, 64, 128, 256)
SEEDS = (12933, 84519)
PS_MS = 1_000_000_000
TARGET = 10.


class Measures(C.Structure):
    _fields_ = [(k, C.c_double) for k in ("gpu", "media", "dual", "gpu_media", "qd_area", "code_active", "raw_active")] + [
        (k, C.c_int64) for k in ("reads", "code_reads", "raw_reads", "senses", "max_qd")]


def build():
    OUT.mkdir(exist_ok=True)
    subprocess.run(["g++", "-std=c++17", "-O3", "-Wall", "-Wextra", "-Werror", "-fPIC",
                    "-shared", str(HERE/"shared.cpp"), "-o", str(OUT/"shared.so")], check=True)


@lru_cache(None)
def library(name="shared.so"):
    f = C.CDLL(str((OUT/name).resolve())).simulate
    f.restype = C.c_int
    f.argtypes = [C.c_void_p]*5 + [C.c_int]*5 + [C.c_void_p]*3 + [C.c_int64, C.POINTER(Measures)]
    return f


@lru_cache(None)
def trace(b):
    with np.load(OUT/f"stages.b{b}.npz") as file:
        d = dict(file)
    d["gpu"] = np.asarray(np.rint(np.column_stack([d["pre_ms"], d["post_ms"], d["rerank_ms"]])*PS_MS), dtype="int64", order="C")
    assert d["gpu"].shape == (1024//b,3) and np.all(d["gpu"]>0)
    for kind, low, high in (("code",7500000,11250000),("raw",0,7500000)):
        pages, offsets = d[f"{kind}_pages"], d[f"{kind}_offsets"]
        assert offsets.dtype == np.int64 and pages.dtype == np.int32
        assert len(offsets)==1024//b+1 and offsets[0]==0 and offsets[-1]==len(pages)
        assert pages.min()>=low and pages.max()<high and np.all(np.diff(offsets)>=0)
    assert d["exact_order_rows"]==1024 and d["recall"]>=.95
    return d


def memory(d, workers):
    required = workers*int(d["max_slot_page_buffer_bytes"])
    assert required <= int(d["stage_buffer_bytes"])
    return float(d["peak_gib"])+int(d["slot_metadata_bytes"])*workers/(1<<30)


def invoke(d, stamps, rows, qd, workers, mode, bounded, trim):
    ready=np.ascontiguousarray(stamps[:,-1],dtype="int64")
    rows=np.ascontiguousarray(rows,dtype="int32")
    done=np.empty(len(rows),dtype="int64")
    gpu=d["gpu"]
    m=Measures()
    physical=library("shared_gate.so" if mode==3 else "shared.so")
    rc=physical(*(a.ctypes.data for a in (gpu,d["code_pages"],d["code_offsets"],d["raw_pages"],d["raw_offsets"])),
                 len(rows),workers,qd,mode,int(bounded),ready.ctypes.data,rows.ctypes.data,
                 done.ctypes.data,trim,C.byref(m))
    if rc:raise RuntimeError(f"controller error {rc}")
    assert np.all(done>=ready) and m.max_qd<=qd and m.dual<=m.media and m.gpu_media<=min(m.gpu,m.media)
    assert workers>1 or m.gpu_media==0
    assert mode in (0,3) or m.dual==0
    return done,m


def arrivals(b, rate, seed, seconds):
    groups=max(48,round(rate*seconds/b))
    rng=np.random.default_rng(seed)
    stamps=np.rint(np.cumsum(rng.exponential(1000/rate,groups*b))*PS_MS).astype("int64").reshape(groups,b)
    rows=rng.integers(0,1024//b,groups).astype("int32")
    return stamps,rows


def run(b,qd,workers,rate,seed,seconds,mode=0,bounded=False):
    d=trace(b)
    assert memory(d,workers)<=7.
    stamps,rows=arrivals(b,rate,seed,seconds)
    trim=len(rows)//5
    start=int(stamps[trim-1,-1])
    done,m=invoke(d,stamps,rows,qd,workers,mode,bounded,start)
    latency=(done[trim:,None]-stamps[trim:])/PS_MS
    elapsed=(int(done.max())-start)
    retained=rows[trim:]
    # The last-arriving batch may complete before an earlier one in the pipeline.
    completed=retained.size*b*1000*PS_MS/elapsed
    rate_real=retained.size*b*1000*PS_MS/(stamps[-1,-1]-start)
    counts=[int(np.diff(d[k+"_offsets"])[retained].sum()) for k in ("code","raw")]
    result=dict(b=b,qd=qd,workers=workers,mode=("overlap","separate","zero","paired")[mode],bounded=bounded,
                offered_qps=rate,realized_offered_qps=float(rate_real),completed_qps=float(completed),
                seed=seed,seconds=seconds,queries=int(latency.size),mean_ms=float(latency.mean()),
                tail_half_mean_ms=float(latency[len(latency)//2:].mean()),p99_ms=float(np.percentile(latency,99)),
                gpu_sw_busy=m.gpu/elapsed,media_busy=m.media/elapsed,concurrent_gpu_media=m.gpu_media/elapsed,
                simultaneous_code_raw=m.dual/elapsed,overlap_within_media=m.dual/max(1.,m.media),
                code_active=m.code_active/elapsed,raw_active=m.raw_active/elapsed,
                average_qd_active=m.qd_area/max(1.,m.media),peak_qd=int(m.max_qd),
                completed_page_GBps=m.reads*4096*1000/elapsed,
                active_page_GBps=m.reads*4096*1000/max(1.,m.media),
                physical_return_pages=int(m.reads),code_returns=int(m.code_reads),raw_returns=int(m.raw_reads),
                sense_issues=int(m.senses),code_pages_q=counts[0]/latency.size,raw_pages_q=counts[1]/latency.size,
                logical_rerank_GBps=completed*262144/1e9,
                memory_gib=memory(d,workers),recall=float(d["recall"]))
    # Steady demand in the second half, latency ceiling and sustainable achieved rate.
    # Resource occupancy is measured on the retained wall-time interval, bounded by construction.
    result["passed"] = bool(max(result["mean_ms"],result["tail_half_mean_ms"]) <= TARGET
                            and completed>=.975*rate_real
                            and max(result["gpu_sw_busy"],result["media_busy"])<1.)
    return result


@lru_cache(None)
def isolate(b,qd,bounded=False):
    d=trace(b)
    groups=1024//b
    # Inter-batch gaps exceed single-batch duration; resource occupancy and cache survive.
    stamps=(np.arange(groups,dtype="int64")*100*PS_MS).reshape(-1,1)
    rows=np.arange(groups,dtype="int32")
    done,m=invoke(d,stamps,rows,qd,1,0,bounded,0)
    ms=(done-stamps[:,0])/PS_MS
    assert np.max(ms)<100.
    slices=d["gpu"].sum(1)/PS_MS
    pages=len(d["code_pages"])+len(d["raw_pages"])
    assert m.reads==pages
    if qd==8 and not bounded:
        assert np.allclose(ms-slices,d["old_code_ms"]+d["old_raw_ms"],rtol=0,atol=.001)
    return ms,dict(b=b,qd=qd,mean_service_ms=float(ms.mean()),gpu_ms=float(slices.mean()),
            media_ms=float((ms-slices).mean()),active_GBps=pages*4096/(m.media/1000),peak_qd=m.max_qd)


def operating_ceiling(b,qd,w,bounded=False):
    ms,iso=isolate(b,qd,bounded)
    return min(1000*b/max(iso["gpu_ms"],iso["media_ms"]),1000*b*w/iso["mean_service_ms"])


def serial_short(b,qd,rate):
    times,_=isolate(b,qd)
    stamps,rows=arrivals(b,rate,7017,2.)
    sums=np.cumsum(times[rows])
    arrivals_ms=stamps/PS_MS
    start=np.maximum.accumulate(arrivals_ms[:,-1]-np.r_[0.,sums[:-1]])
    lat=(start+sums)[:,None]-arrivals_ms
    kept=lat[len(rows)//5:]
    return max(kept.mean(),kept[len(kept)//2:].mean())<=TARGET


def screen(args):
    b,qd,w=args
    cap=operating_ceiling(b,qd,w)
    _,iso=isolate(b,qd)
    if iso["mean_service_ms"]+(b-1)*500/cap > TARGET+1:
        return dict(b=b,qd=qd,workers=w,rate=0,screened=[],note="isolated service + expected batch fill exceeds target with margin")
    last=0.
    checks=[]
    for fraction in (.98,.925,.86,.79,.72,.64,.56,.48,.40,.32,.22):
        rate=round(cap*fraction,1)
        if w==1:
            ok=serial_short(b,qd,rate)
        else:
            t=run(b,qd,w,rate,7017,1.)
            ok=t["passed"]
        checks.append((rate,bool(ok)))
        if ok:
            if last:
                mid=round((rate+last)/2,1)
                ok2=serial_short(b,qd,mid) if w==1 else run(b,qd,w,mid,7017,1.)["passed"]
                checks.append((mid,bool(ok2)))
                if ok2:rate=mid
            return dict(b=b,qd=qd,workers=w,rate=rate,screened=checks)
        last=rate
    return dict(b=b,qd=qd,workers=w,rate=0,screened=checks)


def confirm(qd, options):
    ranked=sorted((r for r in options if r["rate"]>0),key=lambda r:r["rate"],reverse=True)
    assert ranked,qd
    # Confirm three highest training candidates. Persist every test; never replace longer
    # confirmations with a short-screen value.
    active=[(r["rate"],r["b"],r["workers"]) for r in ranked[:3]]
    attempts=[]
    for _ in range(20):
        rate,b,w=max(active)
        active.remove((rate,b,w))
        trials=[run(b,qd,w,rate,seed,8.) for seed in SEEDS]
        ok=all(t["passed"] for t in trials)
        attempts.append(dict(rate=rate,b=b,workers=w,passed=ok,trials=trials))
        if ok:break
        active.append((round(rate*.945,1),b,w))
    if not attempts[-1]["passed"]:raise RuntimeError(f"No passing point {qd}: {[(x['rate'],x['b']) for x in attempts]}")
    return dict(qd=qd, best=attempts[-1], attempts=attempts)


def code_test():
    old=C.CDLL(str(Path("build/laion-ivf/graph-v1/hbf_read.so").resolve()))
    old.estimate.argtypes=[C.c_void_p,C.c_int,C.c_void_p]
    old.estimate.restype=C.c_uint64
    old.reset.argtypes=[C.c_bool]
    rng=np.random.default_rng(221)
    for n in (2,9,74,552,3081):
        a=rng.integers(0,2000,size=n).astype("i4")
        z=np.empty(0,dtype="i4")
        d=dict(gpu=np.ones((1,3),dtype="i8"),code_pages=a,code_offsets=np.array([0,n],dtype="i8"),
               raw_pages=z,raw_offsets=np.zeros(2,dtype="i8"))
        done,m=invoke(d,np.zeros((1,1),dtype="i8"),np.zeros(1,dtype="i4"),8,1,0,False,0)
        old.reset(True)
        counts=(C.c_uint64*2)()
        assert int(done[0])-3 == old.estimate(a.ctypes.data,n,C.byref(counts))
    # Force overlap with alternating producer/consumer reads at a common global credit limit.
    d=dict(gpu=np.tile(np.array([10000000,10000000,10000000],dtype="i8"),(2,1)))
    for stage,off in (("code",7500000),("raw",0)):
        d[stage+"_pages"]=np.arange(off,off+4096,dtype="i4")
        d[stage+"_offsets"]=np.array([0,2048,4096],dtype="i8")
    stamp=np.zeros((12,1),dtype="i8")
    rows=np.arange(12,dtype="i4")%2
    for mode in (0,1,2):
        done,m=invoke(d,stamp,rows,32,4,mode,False,0)
        assert m.gpu==360000000 and m.max_qd<=32
        assert (m.reads==12*4096 if mode!=2 else m.reads==0)
        if mode==0:assert m.dual>0
        if mode==2:assert m.media==0 and max(done)==m.gpu


def save(path,obj):
    tmp=path.with_suffix(".part")
    tmp.write_text(json.dumps(obj,indent=2))
    tmp.replace(path)


def write_csv(path, rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def main(jobs):
    build()
    code_test()
    iso=[isolate(b,q)[1] for b in BATCHES for q in DEPTHS]
    write_csv(OUT/"isolated.csv",iso)
    print("isolation B4",[(r["qd"],round(r["active_GBps"],3)) for r in iso if r["b"]==4],flush=True)
    configs=[(b,q,w) for b in BATCHES for q in DEPTHS for w in (1,2,4)]
    with ThreadPoolExecutor(jobs) as pool:
        short=list(pool.map(screen,configs))
        save(OUT/"screen.json",short)
        work=[(q,[r for r in short if r["qd"]==q and (r["workers"]>1)==p])
              for q in DEPTHS for p in (False,True)]
        confirmed=list(pool.map(lambda args:confirm(*args),work))
        save(OUT/"confirmed.json",confirmed)
        rows=[]
        for group in confirmed:
            win=group["best"]
            for r in win["trials"]:
                rows.append(dict(comparison="qualified peak",**r))
        write_csv(FIG/"hbf30_pipeline_trials.csv",rows)
        # Same rows, arrivals and executor scheduling policy, changing one constraint at a time.
        control=[]
        for group in confirmed[1::2]:
            win=group["best"]
            for seed in SEEDS:
                for label,w,mode,bounded in (("separate code/raw",win["workers"],1,False),
                                             ("common workload single slot",1,0,False),
                                             ("zero media",win["workers"],2,False),
                                             ("bounded two-channel",win["workers"],0,True)):
                    control.append((label,win["b"],group["qd"],w,win["rate"],seed,mode,bounded))
        def compare(args):
            label,b,q,w,rate,seed,mode,bounded=args
            return dict(comparison=label,**run(b,q,w,rate,seed,8.,mode,bounded))
        rows.extend(pool.map(compare,control))
        write_csv(FIG/"hbf30_pipeline_trials.csv",rows)
    for group in confirmed:
        best=group["best"]
        print(group["qd"],best["b"],best["workers"],round(mean(t["completed_qps"] for t in best["trials"]),2),
              round(mean(t["mean_ms"] for t in best["trials"]),3),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs",type=int,default=4)
    args=parser.parse_args()
    main(args.jobs)

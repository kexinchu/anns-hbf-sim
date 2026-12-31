"""Build causal per-wave address requests and account for address production time."""
from functools import lru_cache
import ctypes
import os
from pathlib import Path
import subprocess
from time import perf_counter_ns

import numpy as np

TRACES = Path("build/cube_scale/stages")
STRICT = Path("build/laion-ivf/strict256")
PREFIX = Path("build/stream30/prefix")
OUT = Path("build/stream30/workload")
BASE = 7_500_000
HOT = 6_500_000
POLICIES = ("monolithic", "wait", "early", "half", "last", "code_only")


def ranked_unique(pages):
    """Retain first-seen candidate rank when several queries hit the same physical page."""
    _, first = np.unique(pages, return_index=True)
    return np.ascontiguousarray(pages[np.sort(first)], dtype=np.int32)


def speculative_reference(ids, include_raw=True):
    # Rank-major to interleave queries in a batch; cold long-code reads take
    # precedence over speculative raw reads if controller credits are exhausted.
    ranked = ids.T.ravel()
    codes = ranked[(ranked >= HOT)] // 8 + BASE
    if not include_raw:
        return ranked_unique(codes)
    raw = ranked[:256*len(ids)]
    raw = raw[raw >= 0] // 4
    return ranked_unique(np.concatenate((codes, raw)))


@lru_cache(None)
def native_planner():
    src=Path(__file__).with_name("workload_pages.cpp")
    OUT.mkdir(parents=True,exist_ok=True)
    so=OUT/"workload_pages.so"
    if not so.exists() or so.stat().st_mtime_ns<src.stat().st_mtime_ns:
        tmp=OUT/f"workload_pages.{os.getpid()}.so"
        subprocess.run(["g++","-O3","-std=c++17","-Wall","-Werror","-shared","-fPIC",str(src),"-o",str(tmp)],check=True)
        tmp.replace(so)
    dll=ctypes.CDLL(str(so.resolve()))
    fn=dll.predicted_pages
    fn.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_bool,ctypes.c_void_p]
    fn.restype=ctypes.c_int
    return fn


def speculative(ids,include_raw=True):
    """Native publication path, identical to rank-ordered reference stable dedup."""
    ids=np.ascontiguousarray(ids,dtype=np.int32)
    b,k=ids.shape
    assert k==512
    out=np.empty(b*(768 if include_raw else 512),dtype=np.int32)
    n=native_planner()(ids.ctypes.data,b,include_raw,out.ctypes.data)
    return out[:n]


def final_code_plan(ids):
    # Mirror the original Spill.search page-to-record mapping on the CPU.
    cold = ids >= HOT
    values = ids[cold]
    pages, inv = np.unique(values//8, return_inverse=True)
    loc = np.zeros(ids.shape, dtype=np.int32)
    loc[cold] = 8*inv + values%8
    return (pages + BASE).astype(np.int32), loc


def measured(fn, arg, repeats=5):
    times=[]
    for _ in range(repeats):
        start=perf_counter_ns()
        output=fn(arg)
        times.append((perf_counter_ns()-start)/1.e6)
    return output,float(np.median(times))


def timing_sample(path, dependency, measured_costs):
    """All policies using the same underlying trace must share its planning sample."""
    OUT.mkdir(parents=True,exist_ok=True)
    stamp=dependency.stat().st_mtime_ns
    if path.exists():
        with np.load(path) as stored:
            if int(stored["prefix_mtime_ns"])==stamp:
                return stored["costs"]
    tmp=Path(str(path)+f".{os.getpid()}.tmp")
    with tmp.open("wb") as out:
        np.savez(out,prefix_mtime_ns=stamp,costs=measured_costs)
    tmp.replace(path)
    return measured_costs


@lru_cache(None)
def canonical(b):
    with np.load(TRACES/f"30m.fixed.b{b}.npz") as src:
        trace=dict(src)
    short=np.load(STRICT/"30m.p480.k512.short.npy")[256:].reshape(-1,b,512)
    with np.load(STRICT/"30m.p480.k512.final.npz") as f:
        final=f["ids"][256:].reshape(-1,b,256)
    code=[]
    raw=[]
    code_plan_time=[]
    for i,(s,ids) in enumerate(zip(short,final)):
        (c,_),cost=measured(final_code_plan,s)
        r=np.unique(ids//4).astype(np.int32)
        for k,actual in enumerate((c,r)):
            l,h=trace["wave_offsets"][i,k]
            np.testing.assert_array_equal(actual,trace["pages"][l:h])
        code.append(c)
        raw.append(r)
        code_plan_time.append(cost)
    costs=timing_sample(OUT/f"b{b}.mandatory_planner.npz",STRICT/"30m.p480.k512.short.npy",np.asarray(code_plan_time))
    return trace,short,final,code,raw,costs


@lru_cache(None)
def prefix_data(b,chunk,include_raw):
    path=prefix_path(b,chunk)
    with np.load(path) as f:
        data=dict(f)
    ids=data["prefix_ids"]
    gpu=np.asarray(data["gpu_ms"],dtype="f8")
    nr,C=gpu.shape
    assert ids.shape==(nr,C,b,512) and C*chunk==480 and nr*b==1024
    spec=[]
    costs=np.zeros_like(gpu)
    for r in range(nr):
        stages=[]
        for s in range(C):
            arr,ms=measured(lambda x:speculative(x,include_raw),ids[r,s])
            np.testing.assert_array_equal(arr,speculative_reference(ids[r,s],include_raw))
            stages.append(arr)
            costs[r,s]=ms
        spec.append(stages)
    # Keeps calibration samples stable between sweep invocations. The address
    # lists themselves are reproduced strictly from the currently revealed IDs.
    OUT.mkdir(parents=True,exist_ok=True)
    timing=OUT/f"b{b}.c{chunk}.{'both' if include_raw else 'code'}.native_planner.npz"
    costs=timing_sample(timing,path,costs)
    return data,ids,gpu,spec,costs


def prefix_path(b,chunk):
    resident=PREFIX/"resident"/f"b{b}.c{chunk}.npz"
    if resident.is_file():
        return resident
    return PREFIX/f"b{b}.c{chunk}.npz"


def enabled(policy,s,C):
    return (policy in ("early","code_only") or
            (policy=="half" and 2*(s+1)>=C) or (policy=="last" and s==C-1))


@lru_cache(None)
def load(b,chunk,policy):
    """Return aligned GPU-stage, speculative page and gated demand arrays for media.prepare."""
    assert policy in POLICIES
    trace,short,final,code,raw,code_plan=canonical(b)
    old=trace["gpu_ms"]
    nr=len(old)
    if policy=="monolithic":
        C=1
        gpu=old.copy()
        prefix_ids=short[:,None]
        prefix_source=str(TRACES/f"30m.fixed.b{b}.npz")
        scan=old[:,:1].copy()
        plan=np.zeros_like(scan)
        spec=[[None]*3 for _ in range(nr)]
        baseline_peak=float(trace["peak_gib"])
    else:
        prefix,prefix_ids,scan,all_spec,all_plan=prefix_data(b,chunk,policy!="code_only")
        C=scan.shape[1]
        active=[enabled(policy,s,C) for s in range(C)]
        plan=all_plan*np.array(active)[None,:]
        gpu=np.column_stack((scan+plan,old[:,1:]))
        # Prefix worker returns host candidate IDs. Debit final cold page dedup,
        # offsets and decoder-slot planning before the long-code demand gate.
        gpu[:,C-1]+=code_plan
        inactive=np.empty(0,dtype=np.int32)
        spec=[[(all_spec[r][s] if active[s] else None) for s in range(C)]
               +[inactive if any(active) else None,None] for r in range(nr)]
        peak=float(prefix.get("peak_gib",0.))
        baseline_peak=max(peak,float(trace["peak_gib"]))
        prefix_source=str(prefix_path(b,chunk))
    needs=[[None]*(C-1)+[code[r],raw[r],None] for r in range(nr)]
    pool=[]
    outcomes=[]
    for r in range(nr):
        proposed=[x for x in spec[r] if x is not None and len(x)]
        hints=np.unique(np.concatenate(proposed)) if proposed else np.empty(0,np.int32)
        union=np.union1d(np.union1d(code[r],raw[r]),hints)
        pool.append(len(union))
        shortraw=np.unique(short[r]//4)
        hc=hints[hints>=BASE]
        hr=hints[hints<BASE]
        cold_replaced=len(np.setdiff1d(hc,code[r],assume_unique=True))
        raw_wrong=np.setdiff1d(hr,raw[r],assume_unique=True)
        raw_replaced=len(np.setdiff1d(raw_wrong,shortraw,assume_unique=True))
        outcomes.append((len(hc),len(hr),cold_replaced,raw_replaced,len(raw_wrong)-raw_replaced))
    outcomes=np.asarray(outcomes)
    # reserve existing stage buffer once, then charge the shortfall for extra slots.
    return dict(gpu_ms=gpu,spec=spec,needs=needs,peak_gib=baseline_peak,
                budget_pages=max(pool),max_slot_pages=max(pool),
                stage_reserved_bytes=int(trace["stage_buffer_bytes"]),slot_metadata_bytes=int(trace["slot_metadata_bytes"]),
                recall=float(trace["recall"]),b=b,chunk=chunk,policy=policy,scan_ms=scan,
                planning_ms=plan,code_planning_ms=code_plan if policy!="monolithic" else np.zeros(nr),
                prefix_path=prefix_source,final_short=short,final_raw=raw,
                candidate_hints=outcomes,hint_fields=("long_hints","raw_hints","cold_replaced","raw_replaced","raw_longrank_rejected"),
                measurement="isolated measured monolithic GPU+software and refine/rerank suffix; block scan and page-planner samples separate",
                raw_short_pages=[np.unique(x//4).astype("i4") for x in short])

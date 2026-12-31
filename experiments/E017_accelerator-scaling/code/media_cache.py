"""Exact E016 media lookup for two release groups, in original trace row order.

    python media_cache.py FRESH_RAW_FOLDER --workers 2
    from media_cache import load
    cache = load("experiments/E016_batch-flow/results/gpu-001/raw", FRESH_RAW_FOLDER)
    elapsed_ms = cache.time(row_index_in_trace, gap_ms)

All durations are from the *first HBF release*. Use the actual gap after
accounting for preceding HBF work. Non-split batches use gap 0. The cache never
charges route/issue/score costs, changes page order, or interpolates timings.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from functools import lru_cache
import hashlib
import json
import math
import operator
from pathlib import Path
import subprocess
import tempfile
from threading import local

import numpy as np

BASE = Path(__file__).resolve().parents[2] / "E016_batch-flow"
SOURCE = BASE / "code/media.cpp"
DATASETS = {"gpu-001": "flow-001", "edge-001": "edge-flow-001"}
CLOCK = 3_000_000_000  # ticks per ms, as in E016
QD, SENSE, TX, LAND = 20_000, 60_000_000, 64_000, 4096
VERSION = 1


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _sha(path):
    with Path(path).open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def _tick(ms):
    """Nearest tick, positive half ties upward, matching C++ llround."""
    x = float(ms) * CLOCK
    if not (0 <= x < (1 << 59)):
        raise ValueError("gap_ms must be finite, nonnegative, and representable")
    k = int(x)
    return k + (x - k >= .5)


@lru_cache(maxsize=1)
def _engine():
    with tempfile.TemporaryDirectory() as tmp:
        so = Path(tmp) / "media.so"
        subprocess.run(["g++", "-O3", "-std=c++17", "-fPIC", "-shared",
                        str(SOURCE), "-o", str(so)], check=True)
        replay = ct.CDLL(str(so)).replay
        replay.restype = ct.c_double
        replay.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p]
    return replay


_scratch = local()


def _exact(pages, first, gap_ticks):
    """Call the unmodified E016 shared-credit integer clock, without copying pages."""
    n = len(pages)
    if not n:
        return 0
    if not hasattr(_scratch, "ready") or _scratch.ready.size < n:
        _scratch.ready = np.empty(n, dtype="f8")
    ready = _scratch.ready[:n]
    ready[:first] = 0
    ready[first:] = gap_ticks / CLOCK
    return _tick(_engine()(n, pages.ctypes.data, ready.ctypes.data))


def _fixed(raw):
    """Read offsets only. Page payloads stay mmap-backed."""
    with np.load(raw / "trace.npz", allow_pickle=False) as f:
        d = f["data"]
        fields = f["columns"].tolist()
    _check([fields[j] for j in (0,1,2,3,12,13,20)] ==
           ["rep","lo","b","split","first","n","offset"], "unexpected trace schema")
    pages = np.memmap(raw / "pages.i32", dtype="<i4", mode="r")
    first, length, offset = d[:,[12,13,20]].astype("i8").T
    _check(np.all((first>0)&(length>=first)) and
           np.all((d[:,3]==0)==(first==length)) and
           np.array_equal(offset,np.cumsum(np.r_[0,length[:-1]])) and
           int(length.sum())==pages.size, "trace/page boundaries disagree")
    return d, pages, first, length, offset


def _archive(raw, verify_pages):
    """Map E016's sorted time lines back to original GPU trace row positions."""
    name = raw.parent.name
    flow = raw.parents[1] / DATASETS[name]
    with (flow / "run.json").open() as f:
        record = json.load(f)
    _check(record["status"]=="completed" and record["exit_code"]==0, "incomplete E016 flow")
    source_key = "experiments/E016_batch-flow/code/media.cpp"
    _check(_sha(SOURCE)==record["source_versions"]["sha256"][source_key], "E016 clock changed")
    fingerprints = {}
    for key in ("inputs.json","timelines.npz"):
        item=flow/"raw"/key
        fingerprints[key]=_sha(item)
        ref=f"experiments/E016_batch-flow/results/{flow.name}/raw/{key}"
        _check(fingerprints[key]==record["raw_sha256"][ref], f"unverified {item}")
    manifest = json.loads((flow/"raw/inputs.json").read_text())
    for key in ("trace.npz","pages.i32"):
        ref=f"experiments/E016_batch-flow/results/{name}/raw/{key}"
        fingerprints[key]=manifest[ref]
        if verify_pages or key!="pages.i32":
            _check(_sha(raw/key)==manifest[ref], f"unverified {raw/key}")
    d,pages,first,length,offset = _fixed(raw)
    nominal = d[:,22] if name=="edge-001" else d[:,2]
    c = np.full(len(d),-1,dtype="i8")
    early = []
    with np.load(flow/"raw/timelines.npz",allow_pickle=False) as lines:
        _check(lines["columns"].tolist()[3:6]==["last","media_start","media_done"], "bad time columns")
        for batch in np.unique(nominal.astype("i8")):
            for split in (0,1):
                rows = np.flatnonzero((nominal==batch)&(d[:,3]==split))
                if not rows.size:
                    continue
                rows = rows[np.lexsort((d[rows,1],d[rows,0]))]
                _check(np.array_equal(d[rows,1],np.tile(np.arange(0,1024,batch),2)),
                       "query ordering changed")
                kind = "delay" if split else "bulk"
                t = lines[f"{kind}_b{batch}_w1"].reshape(-1,9)
                # Bulk and delay publish all pages at once, preserving their
                # own stored FIFO order. Recover the original integer duration.
                c[rows] = np.rint((t[:,5]-t[:,4])*CLOCK).astype("i8")
                if split:
                    prefix=f"early_b{batch}_w"
                    for key in lines.files:
                        if key.startswith(prefix):
                            t = lines[key].reshape(-1,9)
                            for i, (end, start, finish) in zip(rows,t[:,3:6]):
                                early.append((int(i),_tick(max(0.,end-start)),_tick(finish-start)))
    _check((c>0).all(), "incomplete zero-gap timings")
    return (d,pages,first,length,offset),c,np.unique(early,axis=0),fingerprints


def _floor(first):
    # The first page of group 2 cannot use a credit before k prior landings.
    # This is a *lower* bound on its possible start, never an approximation.
    k = np.maximum(first-QD+1,0)
    return np.where(k>0, SENSE+TX+k*LAND, 0)


class MediaCache:
    """Immutable trace and timings, plus per-instance exact overlap memoization."""
    def __init__(self, trace, a, b, c, rows, token, warm):
        self.data,self.pages,first,length,offset = trace
        self._first,self._n,self._off = [x.tolist() for x in (first,length,offset)]
        self._a,self._b,self._c = [x.tolist() for x in (a,b,c)]
        self._floor = _floor(first).tolist()
        self._token = token.tolist()
        self._active = np.zeros(len(a),dtype=bool)
        self._active[rows] = True
        self._memo = {}
        self.hits = {"C":0,"A+B":0,"memo":0,"replay":0}
        for j, gap, duration in warm:
            self._remember(int(j),int(gap),int(duration))
        self.A,self.B,self.C = [x/CLOCK for x in (a,b,c)]

    def _remember(self,i,gap,value):
        _check(self._memo.setdefault((self._token[i],gap),value)==value, "inconsistent duplicate timing")

    def _lookup(self,i,gap):
        if gap<=self._floor[i] or self._first[i]==self._n[i]:
            self.hits["C"]+=1
            return self._c[i]
        if gap>=self._a[i]:
            self.hits["A+B"]+=1
            return gap+self._b[i]
        key=self._token[i],gap
        prior=self._memo.get(key)
        if prior is not None:
            self.hits["memo"]+=1
            return prior
        off=self._off[i]
        value=_exact(self.pages[off:off+self._n[i]],self._first[i],gap)
        self._memo[key]=value
        self.hits["replay"]+=1
        return value

    def time(self, row_index_in_trace, gap_ms=0.0):
        """Return ms to final landing relative to the first group's release.

        row_index_in_trace is the zero-based *unsorted* data row in trace.npz.
        The exact input gap uses E016's 1/3000 ns clock, not a time grid.
        """
        i=operator.index(row_index_in_trace)
        if not 0<=i<len(self._n) or not self._active[i]:
            raise IndexError("row absent from the precomputed E016 trace")
        g=_tick(gap_ms)
        if g and self._first[i]==self._n[i]:
            raise ValueError("use gap_ms=0 for unsplit batches")
        if g>((1<<59)-1-self._n[i]*(SENSE+TX+LAND)-1024):
            raise ValueError("gap_ms outside E016 clock range")
        return self._lookup(i,g)/CLOCK


def load(e016_raw_folder, precomputed_data_folder):
    """Read one workload from the shared output directory; no new files are written."""
    raw, dest = Path(e016_raw_folder),Path(precomputed_data_folder)
    name=raw.parent.name
    meta=json.loads((dest/"media-cache.json").read_text())
    _check(meta["version"]==VERSION and _sha(SOURCE)==meta["media_sha256"], "clock format mismatch")
    info=meta["workloads"][name]
    item=dest/(name+".npz")
    _check(info["output_sha256"]==_sha(item), "cache file changed")
    _check(info["inputs"]["trace.npz"]==_sha(raw/"trace.npz"), "trace changed")
    # A complete precomputation verifies both multi-GB page files. Reuse the
    # verified metadata on load, re-hashing only if the page file has moved.
    stat=(raw/"pages.i32").stat()
    if [stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns]!=info["pages_stat"]:
        _check(info["inputs"]["pages.i32"]==_sha(raw/"pages.i32"), "pages changed")
    with np.load(item,allow_pickle=False) as f:
        return MediaCache(_fixed(raw),*(f[k] for k in ("A_ticks","B_ticks","C_ticks","rows","token","warm")))


def _small_rows(d,name):
    nominal=d[:,22] if name=="edge-001" else d[:,2]
    rows=[]
    for size in ([16,44] if name=="edge-001" else [2,16]):
        for split in [0,1]:
            pick=np.flatnonzero((nominal==size)&(d[:,3]==split))
            rows.extend((int(pick[0]),int(pick[np.argmin(d[pick,2])])))
    return np.unique(rows)


def _prepare(name, dest, workers, sample):
    raw=BASE/"results"/name/"raw"
    trace,c,early,inputs=_archive(raw,not sample)
    d,pages,first,length,off=trace
    selected=_small_rows(d,name) if sample else np.arange(len(d))
    token=np.full(len(d),-1,dtype="i8")
    a=np.full(len(d),-1,dtype="i8")
    b=np.full(len(d),-1,dtype="i8")
    # Reuse existing simultaneous clocks only for byte-identical FIFO streams.
    known={}
    streams={}
    work={}
    need={}
    def tag(start,n):
        return hashlib.sha256(pages[start:start+n]).digest()
    for j in selected:
        key=tag(off[j],length[j])
        _check(known.setdefault(key,int(c[j]))==c[j], "identical pages gave inconsistent bulk durations")
        token[j]=streams.setdefault((key,int(first[j])),len(streams))
    for j in selected:
        if first[j]==length[j]:
            a[j],b[j]=c[j],0
            continue
        keys=[]
        for start,n in ((off[j],first[j]),(off[j]+first[j],length[j]-first[j])):
            key=tag(start,n)
            if key not in known:
                work[key]=int(start),int(n)
            keys.append(key)
        need[j]=keys
    def standalone(item):
        key,(start,n)=item
        return key,_exact(pages[start:start+n],n,0)
    _engine()
    print(name,"rows",len(selected),"unique new group clocks",len(work),
          "pages",sum(n for _,n in work.values()),flush=True)
    if workers==1:
        known.update(map(standalone,work.items()))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            known.update(pool.map(standalone,work.items()))
    for j,(k1,k2) in need.items():
        a[j],b[j]=known[k1],known[k2]
    eligible=early[np.isin(early[:,0],selected)]
    cache=MediaCache(trace,a,b,c,selected,token,[])
    # Check every archived early time using only A/B/C and fresh overlap replays.
    # Keep any nontrivial overlap results for subsequent accelerators.
    for j,gap,t in eligible:
        value=cache._lookup(int(j),int(gap))
        _check(value==t,f"archived timing mismatch {name} row {j} gap {gap}: {value} != {t}")
    print(name,"E016 early clocks verified",len(eligible),cache.hits,flush=True)
    item=dest/(name+".npz")
    with item.open("xb") as f:
        np.savez_compressed(f,rows=selected,A_ticks=a,B_ticks=b,C_ticks=c,
                            token=token,warm=eligible)
    stat=(raw/"pages.i32").stat()
    return dict(inputs=inputs,output_sha256=_sha(item),rows=len(selected),new_group_clocks=len(work),
                pages_stat=[stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns],
                checked_early_clocks=len(eligible),initial_lookup_counts=cache.hits)


def _precompute(out,workers,sample):
    out.mkdir(parents=True,exist_ok=True)
    for name in ["media-cache.json",*(n+".npz" for n in DATASETS)]:
        if (out/name).exists():
            raise FileExistsError(f"refusing to replace {out/name}")
    meta=dict(version=VERSION,sample=sample,media_sha256=_sha(SOURCE),code_sha256=_sha(Path(__file__)),
              ticks_per_ms=CLOCK,workers=workers,workloads={})
    for name in DATASETS:
        meta["workloads"][name]=_prepare(name,out,workers,sample)
    with (out/"media-cache.json").open("x") as f:
        json.dump(meta,f,indent=2)
        f.write("\n")


def _smoke(workers):
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)
        _precompute(out,workers,True)
        for name in DATASETS:
            x=load(BASE/"results"/name/"raw",out)
            checked=0
            for i in np.flatnonzero(x._active):
                block=x.pages[x._off[i]:x._off[i]+x._n[i]]
                h=x._first[i]
                _check(_exact(block[:h],h,0)==x._a[i],"A mismatch")
                _check(_exact(block[h:],len(block)-h,0)==x._b[i],"B mismatch")
                trials=[0]
                if h<len(block):
                    f=x._floor[i]
                    trials.extend({max(0,f-1),f,f+1,(f+x._a[i])//2,x._a[i]-1,x._a[i],x._a[i]+1})
                for g in trials:
                    truth=_exact(block,h,g)/CLOCK
                    _check(x.time(i,g/CLOCK)==truth and x.time(i,g/CLOCK)==truth,"exact clock mismatch")
                    checked+=1
            print("sample PASS",name,checked,"repeated comparisons",x.hits,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path,nargs="?",help="fresh registered raw folder")
    parser.add_argument("--workers",type=int,choices=(1,2),default=1)
    parser.add_argument("--self-test",action="store_true",help="small temporary sample only")
    args=parser.parse_args()
    if args.self_test:
        if args.out is not None:
            parser.error("self-test uses its own temporary directory")
        _smoke(args.workers)
    elif args.out is not None:
        _precompute(args.out,args.workers,False)
    else:
        parser.error("pass a fresh output folder or --self-test")

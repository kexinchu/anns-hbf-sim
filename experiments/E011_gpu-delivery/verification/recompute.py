"""T025 independent audit. Run from the root. CPU only, with one BLAS thread."""
from pathlib import Path
import ctypes as C
import hashlib
import json
import subprocess
import sys
import tempfile
import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
LAB = EXP.parent
BASE = Path("build/tier30/spann")
D = dict(np.load(BASE/"directory.npz"))
TR = dict(np.load(BASE/"staged/p35.npz"))
GT = np.load("build/laion-ivf/scale/data/30m.gt.npy")[256:1280]
PRIOR = LAB/"E010_partial-layout/results/partial-001/raw"
E10 = dict(np.load(PRIOR/"replay.npz"))
MAP = json.loads((PRIOR/"mappings.json").read_text())
OLDER = dict(np.load(LAB/"E009_aligned-replica/results/paired-001/raw/batches.npz"))
OLD = {k: v[np.argsort(OLDER["data"][:, 0])] for k,v in zip(OLDER["columns"], OLDER["data"].T)}
ARMS = ["full","single","copy5","copy10","copy20"]
NAMES = ["replica","tuple","singleton5","singleton10","singleton20"]
DEPTH = [512, 4096, 20000]
EQ = np.testing.assert_array_equal
assert not sys.flags.optimize
assert json.loads((EXP/"configs/paired.json").read_text()) == dict(seed=111711,batch=4,inflight=1,
    probes=35,queries=1024,repeats=2,warmups=2,block=5,vram_gib=7,depths=DEPTH,min_retention=.9,
    rows=30000000,replica_percent=[0,5,10,20],link_gbs=3072,sink_repeats=3,channels=16,units=20000,sense_us=20)
digest = lambda a: hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
close = lambda a,b: np.testing.assert_allclose(a,b,atol=1e-11,rtol=0)

def fetch(run, n):
    folder = EXP/"results"/run
    meta = json.loads((folder/"run.json").read_text())
    assert meta["status"] == "completed" and meta["exit_code"] == 0
    assert meta["source_versions"]["git"] == "c58dd196480cca6343c08d92487a59fa3953a584"
    sets = [meta["source_versions"]["sha256"], meta["dataset"]["sha256"], meta["raw_sha256"]]
    for files in sets:
        for src, expected in files.items():
            path = Path(src)
            if n == 4 and path.name == "bench.py":
                path = EXP/"configs/smoke-001-bench.py"
            with path.open("rb") as f:
                assert hashlib.file_digest(f,"sha256").hexdigest() == expected, src
    im = meta["dataset"]["page_image"]
    stat = Path(im["path"]).stat()
    assert stat.st_size == im["bytes"] and stat.st_mtime_ns == im["mtime_ns"]
    raw = dict(np.load(folder/"raw/batches.npz"))
    print(run, meta["started_at"], meta["finished_at"], "file hashes", list(map(len,sets)),
          "raw sha", meta["raw_sha256"][str((folder/"raw/batches.npz").relative_to(Path.cwd()))])
    EQ(raw["arms"], ARMS)
    EQ(raw["depths"], DEPTH)
    EQ(raw["capacity_pages"],[20673561,7500000,7875000,8250000,9000000])
    EQ(raw["data"].shape,(10*n,21))
    assert np.isfinite(raw["data"]).all() and np.isfinite(raw["media_ms"]).all()
    assert raw["data"][:,7:].min() > 0
    # Reproduce chronological order, including epochs spent on unreported preheating.
    rng = np.random.default_rng(111711)
    perms = {i:rng.permutation(5) for i in range(n)}
    epochs = 0
    expected = []
    for block in np.array_split(rng.permutation(n), (n+4)//5):
        for repeat in (0,1):
            epochs += 10
            for i in rng.permutation(block):
                for rank,arm in enumerate(perms[i][::1-2*repeat]):
                    epochs += 1
                    expected.append([repeat*256+i,repeat,i*4,arm,rank,epochs])
    EQ(raw["data"][:,:6], expected)
    sel = np.lexsort((raw["data"][:,0],raw["data"][:,3])).reshape(5,2*n)
    out = {key:col[sel] for key,col in zip(raw["columns"],raw["data"].T)}
    for k in ["ids","media_ms","hashes"]:
        out[k] = raw[k][sel]
    idx = np.r_[0:n,256:256+n]
    EQ(out["order"][:,:n]+out["order"][:,n:],4)
    assert out["peak_bytes"].max() <= 7*2**30
    EQ(out["trace_index"], np.tile(idx,(5,1)))
    assert out["ids"].min()>=0 and out["ids"].max()<30000000
    assert np.diff(np.sort(out["ids"],axis=-1),axis=-1).min()>0
    actual = out["ids"][0]
    EQ(out["ids"], np.broadcast_to(actual,out["ids"].shape))
    EQ(actual,TR["answers"].reshape(512,4,10)[idx])
    EQ(actual,OLDER["ids"][np.argsort(OLDER["data"][:,0]),0][idx])
    hits = np.array([sum(len(set(a)&set(b)) for a,b in zip(actual[j],GT[(i%256)*4:(i%256+1)*4]))
                     for j,i in enumerate(idx)])
    EQ(out["hits"],np.tile(hits,(5,1)))
    EQ(hits,TR["data"][idx,2])
    EQ(out["route_ms"],np.tile(TR["data"][idx,3],(5,1)))
    print("hits", hits.sum(),"of",40*len(idx), "peak/GiB",out["peak_bytes"].max()/2**30)
    assert (out["media_ms"][:,:,1,:] >= out["media_ms"][:,:,0,:]).all()
    duration = np.median([out[f"write{k}_ms"] for k in range(3)],axis=0)
    EQ(out["sink_ticks"], np.rint(duration*3e9/out["pages"]))
    minimum = (60_064_000 + out["sink_ticks"]*out["pages"])/3e9
    assert (out["media_ms"][:,:,1,:] >= minimum[:,:,None]-1e-12).all()
    print("residual at 4096/20k vs busy-sink lower bound (ms)",
          np.max(out["media_ms"][:,:,1,1:]-minimum[:,:,None],axis=(1,2)))
    print("write GB/s",out["pages"].sum(1)*4096/duration.sum(1)/1e6)
    for k,name in enumerate(NAMES):
        j = list(E10["names"]).index(name)
        EQ(E10["payload_bytes"][j],raw["capacity_pages"][k]*4096)
        EQ(out["pages"][k], E10["pages"][idx,j])
        EQ(out["hashes"][k,:,0], E10["page_sha256"][idx,j])
        close(out["media_ms"][k,:,0],E10["wait_ms"][idx,j])
    return out

def audit_layout(out, lib):
    """Stable counting owner sort. Identify singleton references by zero neighbors."""
    ids = np.memmap(BASE/"posting_ids.i32","<i4","r")
    off = np.ascontiguousarray(D["record_offsets"],dtype="i8")
    EQ(np.diff(off),D["counts"])
    N = 30_000_000
    loc = np.empty(N,"i4")
    other = np.empty_like(loc)
    lib.assign_slots.argtypes = [C.c_int,C.c_void_p,C.c_void_p,C.c_int,C.c_void_p,C.c_void_p]
    lib.assign_slots.restype = None
    lib.assign_slots(N,ids.ctypes.data,off.ctypes.data,len(off)-1,other.ctypes.data,loc.ctypes.data)
    ref = json.loads((LAB/"E004_single-copy-layout/results/layout-001/raw/input-sha256.json").read_text())
    assert digest(loc) == ref["tuple-slot"]
    other[loc] = np.arange(N,dtype="i4")
    pos = loc[ids]
    del loc
    chosen = np.empty(6_000_000,"i4")
    used = 0
    for h in np.lexsort((np.arange(len(off)-1), -np.diff(off))):
        base, end = off[h:h+2]
        units = pos[base:end] >> 2
        order = np.argsort(units)
        distinct = np.diff(units[order])!=0
        rows = np.sort(order[np.r_[True,distinct] & np.r_[distinct,True]])
        take = min(len(rows)//4*4, len(chosen)-used)
        chosen[used:used+take] = rows[:take] + base
        used += take
        if used == len(chosen):
            break
    assert used == len(chosen) == len(np.unique(chosen))
    aligned = np.r_[0,np.cumsum(np.ceil(np.diff(off)/4).astype("i8"))]
    assert aligned[-1]==20_673_561
    heads = []
    for i in range(512):
        span = slice(4*i,4*i+4)
        request = np.unique(TR["selected_heads"][span][TR["active"][span]]).astype("i8")
        a,b = TR["offsets"][i:i+2]
        EQ(request,TR["page_lists"][a:b])
        heads.append(request)
    lib.check_wait.argtypes = [C.c_void_p,C.c_int,C.c_int,C.c_int64]
    lib.check_wait.restype = C.c_int64
    count = 0
    for arm,name in enumerate(NAMES):
        if arm:
            copies = [0,0,1_500_000,3_000_000,6_000_000][arm]
            records = chosen[:copies]
            pos[records] = N + np.arange(copies,dtype="i4")
            inverse = np.concatenate([other,ids[records]])
            assert MAP[name]["pos"]==digest(pos)
            assert MAP[name]["inverse"]==digest(inverse)
            EQ(inverse[pos],ids)
        samples = {0,19,117,255,258,327,511,int(out["pages"][arm].argmax()),
                   int(out["pages"][arm].argmin()),int(out["sink_ticks"][arm].argmax())}
        for i,u in enumerate(heads):
            if arm == 0:
                v = np.concatenate([np.arange(aligned[k],aligned[k+1],dtype="<i4") for k in u])
                lengths = aligned[u+1]-aligned[u]
                cmd = np.empty((len(u),4),"<i4")
                cmd[:,0],cmd[:,1],cmd[:,2] = aligned[u],np.cumsum(lengths)-lengths,lengths
                records = np.concatenate([ids[off[k]:off[k+1]] for k in u])
                EQ(out["distinct_ids"][:,i],len(np.unique(records)))
            else:
                v = np.unique(np.concatenate([pos[off[k]:off[k+1]] for k in u]) >> 2)
                cmd = np.empty((len(v),4),"<i4")
                cmd[:,0],cmd[:,1],cmd[:,2] = v,np.arange(len(v)),1
            cmd[:,3] = out["epoch"][arm,i]
            assert (len(v),len(cmd)) == (out["pages"][arm,i],out["commands"][arm,i])
            assert list(out["hashes"][arm,i]) == [digest(v),digest(cmd)]
            if i in samples:
                for mode in [0,1]:
                    ticks = int(out["sink_ticks"][arm,i])*mode
                    for k,qd in enumerate(DEPTH):
                        expected = lib.check_wait(v.ctypes.data,len(v),qd,ticks)
                        actual = round(out["media_ms"][arm,i,mode,k]*3e9)
                        assert expected == actual,(arm,i,mode,qd,expected,actual)
                        count += 1
        print(name,"verified page + SQ sha256 for 512, heap samples",sorted(samples),flush=True)
    print("independent heap matches",count)

if __name__ == "__main__":
    print("CPU",sys.version, np.__version__)
    fetch("smoke-001",4)
    out = fetch("paired-001",256)
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        shared = Path(tmp)/"independent.so"
        subprocess.run(["g++","-std=c++17","-O3","-Wall","-Wextra","-Werror","-fPIC","-shared",
                        str(HERE/"independent.cpp"),str(LAB/"E004_single-copy-layout/verification/independent.cpp"),
                        "-o",str(shared)], check=True)
        audit_layout(out,C.CDLL(str(shared)))

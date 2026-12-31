"""CPU-only closed-loop pipeline. All public times are in ms.

Inputs are indexed by the canonical p35 trace_index. By default each block of
256 observations is a fresh closed-loop pass. E011 can pass pre_ms including
route, issue and submission, and post_ms including notification and scoring.
The caller is responsible for charging any additional per-window control costs.
"""
from pathlib import Path
import ctypes
import subprocess
import tempfile
import numpy as np

CLOCK = 3_000_000
COLS = ("admit_ms", "start_ms", "publish_ms", "first_ms", "media_end_ms", "score_ms", "finish_ms")
SRC = Path(__file__).with_name("controller.cpp")


def _parts(pre_ms, post_ms, window, per_pass):
    pre = np.asarray(pre_ms,dtype="f8")
    post = np.asarray(post_ms,dtype="f8")
    assert pre.ndim==1 and post.shape==pre.shape and (pre>=0).all() and (post>=0).all()
    assert np.isfinite(pre).all() and np.isfinite(post).all()
    assert window>=1 and per_pass>=1 and len(pre)%per_pass==0
    return pre,post


def _results(timeline, per_pass):
    data = dict(zip(COLS,timeline.T))
    data["latency_ms"] = data["finish_ms"] - data["admit_ms"]
    data["wait_ms"] = data["media_end_ms"] - data["publish_ms"]
    data["pass_ms"] = data["finish_ms"][per_pass-1::per_pass]
    data["elapsed_ms"] = data["pass_ms"].sum()
    data["qps"] = len(timeline)*4000 / data["elapsed_ms"]
    data["p99_ms"] = np.quantile(data["latency_ms"],.99)
    return data


def replay(pre_ms, post_ms, wait_ms, window, per_pass=256):
    """Serialize HBF barriers. Pipelined GPU work may overlap HBF, never other GPU work.

    Keys include all seven timestamps in COLS, latency_ms, wait_ms (publication
    to return including any controller queueing), elapsed_ms, pass_ms, qps (B4)
    and p99_ms. Times restart from zero at every per_pass boundary.
    """
    pre,post = _parts(pre_ms,post_ms,window,per_pass)
    wait = np.asarray(wait_ms,dtype="f8")
    assert wait.shape==pre.shape and (wait>0).all() and np.isfinite(wait).all()
    a = np.zeros((len(pre),len(COLS)))
    for k in range(0,len(pre),per_pass):
        issued = done = k
        now = media = 0.
        while done<k+per_pass:
            ready = done<issued and a[done,4]<=now
            if not ready and issued<min(k+per_pass,done+window):
                i = issued
                admit = 0. if i<k+window else a[i-window,6]
                send = now+pre[i]
                first = max(send,media)
                media = first+wait[i]
                a[i,:5] = (admit,now,send,first,media)
                now = send
                issued += 1
            else:
                assert done<issued
                score = max(now,a[done,4])
                now = score+post[done]
                a[done,5:] = score,now
                done += 1
    out = _results(a,per_pass)
    out["busy_ms"] = wait.sum()
    return out


def build_engine():
    """Build a temporary local C++ event engine once per Python process."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"controller.so"
        subprocess.run(["g++","-std=c++17","-O3","-Wall","-Werror","-fPIC","-shared",
                        str(SRC),"-o",str(path)],check=True)
        dll = ctypes.CDLL(str(path))
    f = dll.schedule
    f.argtypes = [ctypes.c_int]*3+[ctypes.c_void_p]*6
    f.restype = None
    return f


def rolling(pre_ms,post_ms,pages,offsets,depth,window,per_pass=256,engine=None):
    """Shared all-batch QD, FIFO publication order, credit returned on link completion.

    Pages: flattened int32 array. Offsets: int64 CSR offsets of length nbatches+1.
    The caller chooses the page ordering and must not include future addresses
    in any batch's slice. All channels and bank queues are shared across batches.
    """
    pre,post = _parts(pre_ms,post_ms,window,per_pass)
    if engine is None:
        engine = build_engine()
    p = np.ascontiguousarray(pages,dtype="i4")
    off = np.ascontiguousarray(offsets,dtype="i8")
    assert len(off)==len(pre)+1 and off[0]==0 and off[-1]==len(p)
    assert np.all(np.diff(off)>0) and 1<=depth<=20000 and 1<=per_pass<=256
    a = np.full((len(pre),len(COLS)),-1,dtype="i8")
    counters = np.zeros((len(pre)//per_pass,4),dtype="i8")
    x,y = [np.rint(z*CLOCK).astype("i8") for z in (pre,post)]
    for j,k in enumerate(range(0,len(pre),per_pass)):
        args = [p,off[k:],x[k:],y[k:],a[k:],counters[j]]
        engine(per_pass,window,depth,*(v.ctypes.data for v in args))
    assert (a>=0).all() and (np.diff(a,axis=1)>=0).all()
    assert counters[:,1].max()<=depth and counters[:,2].sum()==len(p)
    out = _results(a/CLOCK,per_pass)
    out.update(busy_ms=counters[:,0].sum()/CLOCK,max_qd=int(counters[:,1].max()),
               completed_pages=int(counters[:,2].sum()),max_media_batches=int(counters[:,3].max()))
    return out

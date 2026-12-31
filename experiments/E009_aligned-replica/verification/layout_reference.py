"""Independent aligned page layout, using E004 verifier's binary heap for timing."""
import ctypes as ct
import hashlib
from pathlib import Path
import subprocess
import tempfile
import numpy as np

HERE=Path(__file__).resolve().parent
UPSTREAM=HERE.parents[1]/"E004_single-copy-layout/verification/independent.cpp"
BASE=Path("build/tier30/spann")
grid=np.array([512,4096,20000])
trace=dict(np.load(BASE/"staged/p35.npz"))
d=dict(np.load(BASE/"directory.npz"))
starts=d["record_offsets"]
assert np.array_equal(d["counts"],np.diff(starts))
# Four 1024-byte rows per data page, no ID and no sharing between lists.
aligned=np.r_[0, np.cumsum(np.ceil(np.diff(starts)/4).astype("i8"))]
assert np.all(np.diff(aligned)*4>=d["counts"]) and np.max(np.diff(aligned)*4-d["counts"])<=3
assert np.array_equal(d["offsets"],np.r_[0,np.cumsum((np.diff(starts)*1028+4095)//4096)])
print("HBF aligned pages and bytes",aligned[-1],aligned[-1]*4096,"GiB",aligned[-1]/2**18)
print("VRAM ID bytes",starts[-1]*4,"tuple saving",1-7500000/aligned[-1])
print("replica padding bytes",(aligned[-1]*4-starts[-1])*1024)
wait=np.empty((512,3),dtype="f8")
digest=[]
count=[]
with tempfile.TemporaryDirectory(dir=HERE) as tmp:
    library=Path(tmp)/"binaryheap.so"
    subprocess.run(["g++","-O3","-std=c++17","-Wall","-Wextra","-Werror","-shared","-fPIC",
                    str(UPSTREAM),"-o",str(library)],check=True)
    method=ct.CDLL(str(library)).barrier
    method.restype=ct.c_int64
    method.argtypes=[ct.c_void_p,ct.c_int,ct.c_int]
    for i in range(512):
        rank=trace["selected_heads"][4*i:4*i+4]
        valid=trace["active"][4*i:4*i+4]
        requested=rank[valid]
        selected=np.unique(requested).astype("i8")
        a,b=trace["offsets"][i:i+2]
        assert np.array_equal(trace["page_lists"][a:b],selected)
        assert d["counts"][requested].sum()==trace["data"][i,9]
        assert len(requested)==trace["data"][i,8]
        assert (d["counts"][selected]>0).all()
        pages=np.concatenate([np.arange(aligned[h],aligned[h+1],dtype="<i4") for h in selected])
        assert (np.diff(pages)>0).all()
        assert len(pages)==np.sum((d["counts"][selected]+3)//4)
        digest.append(hashlib.sha256(pages).hexdigest())
        count.append(len(pages))
        for k,qd in enumerate(grid):
            wait[i,k]=method(pages.ctypes.data,len(pages),int(qd))/3e6
print("aligned pages/q",sum(count)/2048,"mean waits",wait.mean(0),"max",wait.max(0))
print("binary heap",hashlib.sha256(UPSTREAM.read_bytes()).hexdigest())
np.savez_compressed(HERE/"reference.npz",depths=grid,wait=wait,digest=digest,pages=count,
                    base=np.int64(aligned[-1]),sha256=hashlib.sha256(UPSTREAM.read_bytes()).hexdigest())

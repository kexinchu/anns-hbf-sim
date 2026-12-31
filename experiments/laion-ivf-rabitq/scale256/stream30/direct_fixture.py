"""Materialize the original demand page bytes off clock before opening a GPU context."""
from pathlib import Path
import os
import numpy as np

ROOT=Path("build/laion-ivf/scale/data")
STRICT=Path("build/laion-ivf/strict256")
OUT=Path("build/stream30/host")


class HostPages:
    def __init__(self,kind):
        self.pages=np.load(OUT/f"{kind}.ids.npy",mmap_mode="r")
        self.data=np.load(OUT/f"{kind}.data.npy",mmap_mode="r")

    def __getitem__(self,ids):
        idx=np.searchsorted(self.pages,ids)
        if not np.array_equal(self.pages[idx],ids):
            raise ValueError("Unknown physical fixture page")
        return self.data[idx]


def build():
    OUT.mkdir(parents=True,exist_ok=True)
    candidate=np.load(STRICT/"30m.p480.k512.short.npy")
    with np.load(STRICT/"30m.p480.k512.final.npz") as f:
        raw=f["ids"]
    sources=[("cold",ROOT/"30m.refine.pages",np.unique(candidate[candidate>=6_500_000]//8)),
             ("raw",ROOT/"30m.f16",np.unique(raw//4))]
    for kind,path,pages in sources:
        finished=OUT/f"{kind}.ids.npy"
        if finished.exists() and (OUT/f"{kind}.data.npy").exists():
            assert np.array_equal(np.load(finished),pages)
            continue
        temp=OUT/f"{kind}.part.npy"
        source=np.memmap(path,"u1","r").reshape(-1,4096)
        shape=(len(pages),4096) if kind=="cold" else (len(pages),4,512)
        packed=np.lib.format.open_memmap(temp,"w+",dtype="u1" if kind=="cold" else "f2",shape=shape)
        with path.open("rb") as fd:
            for pg in pages:
                os.posix_fadvise(fd.fileno(),int(pg)*4096,4096,os.POSIX_FADV_WILLNEED)
        for i in range(0,len(pages),8192):
            span=pages[i:i+8192]
            packed[i:i+len(span)].view("u1").reshape(-1,4096)[:]=source[span]
        packed.flush()
        temp.replace(OUT/f"{kind}.data.npy")
        np.save(finished,pages)
        print(kind,len(pages),flush=True)


if __name__=="__main__":
    build()

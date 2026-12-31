"""T029. Rebuild all addresses, command epochs and masks without E013 code."""
import ctypes as C
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np

D=Path("experiments/E013_selective-return")
V=D/"verification"
S=Path("build/tier30/spann")
BASE=Path("experiments/E010_partial-layout/results/partial-001/raw")
T=np.load(S/"staged/p35.npz")
P=dict(np.load(BASE/"replay.npz"))
N=30_000_000
SHA=lambda a:hashlib.sha256(a).hexdigest()


def order(n):
    g=np.random.default_rng(130017)
    base=np.stack([g.permutation(5) for _ in range(n)])
    epoch=0
    rows=[]
    for block in np.array_split(g.permutation(n),(n+4)//5):
        for rep in [0,1]:
            shuffled=g.permutation(block)
            epoch+=10 # two unrecorded B4 warmups times five arms
            for i in shuffled:
                for rank,arm in enumerate(base[i] if not rep else base[i,::-1]):
                    epoch+=1
                    rows.append((i+256*rep,rep,4*i,arm,rank,epoch))
    return np.asarray(rows,dtype="i8")


def roots():
    ids=np.fromfile(S/"posting_ids.i32","<i4")
    off=np.ascontiguousarray(np.load(S/"directory.npz")["record_offsets"],dtype="<i8")
    original=np.empty(N,"i4")
    owner=np.empty_like(original)
    with tempfile.TemporaryDirectory(dir=V) as tmp:
        lib=Path(tmp)/"indices.so"
        subprocess.run(["g++","-O3","-std=c++17","-shared","-fPIC","-Wall","-Werror",
                        "experiments/E004_single-copy-layout/verification/independent.cpp","-o",str(lib)],check=True)
        f=C.CDLL(str(lib)).assign_slots
        f.argtypes=[C.c_int,C.c_void_p,C.c_void_p,C.c_int,C.c_void_p,C.c_void_p]
        f.restype=None
        f(N,ids.ctypes.data,off.ctypes.data,len(off)-1,owner.ctypes.data,original.ctypes.data)
    original=original[ids]
    selected=np.load(BASE/"plans.npz")["singleton"]
    frozen=json.loads((BASE/"plans.json").read_text())
    known=json.loads((BASE/"mappings.json").read_text())
    assert SHA(original)==known["tuple"]["pos"]
    assert len(selected)==len(np.unique(selected))==6_000_000
    # Verify the pre-existing E010 copy plan by checking every eligible head.
    pointer=0
    for h in np.argsort(-np.diff(off),kind="stable"):
        if pointer==len(selected):
            break
        v=original[off[h]:off[h+1]]//4
        by_page=np.argsort(v)
        sorted_v=v[by_page]
        solo=(sorted_v!=np.roll(sorted_v,1))&(sorted_v!=np.roll(sorted_v,-1))
        local=np.sort(by_page[solo])
        need=min(len(selected)-pointer,len(local)//4*4)
        np.testing.assert_array_equal(selected[pointer:pointer+need],off[h]+local[:need])
        pointer+=need
    assert pointer==len(selected)
    for pct in (10,20):
        key="singleton"+str(pct)
        part=selected[:N*pct//100]
        assert SHA(part)==frozen[key]["sha256"]
        # Check the full map once, then form smaller per-query slices below.
        run=original.copy()
        run[part]=np.arange(N,N+len(part),dtype="i4")
        assert SHA(run)==known[key]["pos"]
    position=original.copy()
    position[selected]=np.arange(N,N+len(selected),dtype="i4")
    return original,position,off


def mask_of(positions):
    # Sort the distinct scalar positions before summing disjoint bits per page.
    values=np.unique(positions)
    blocks=values//4
    cuts=np.flatnonzero(np.r_[True,blocks[1:]!=blocks[:-1]])
    pages=np.ascontiguousarray(blocks[cuts],dtype="<i4")
    bits=np.left_shift(np.uint32(1),(values%4).astype("u4"))
    bitmap=np.add.reduceat(bits,cuts,dtype="u4")
    assert np.all((bitmap>=1)&(bitmap<=15)) and np.bitwise_count(bitmap).sum()==len(values)
    return pages,bitmap


def batches():
    initial,large,off=roots()
    align=np.r_[0,np.cumsum((np.diff(off)+3)//4)]
    ranks,keep=T["selected_heads"],T["active"]
    for j in range(512):
        ids=np.unique(ranks[4*j:4*j+4][keep[4*j:4*j+4]])
        records=np.concatenate([np.arange(off[h],off[h+1],dtype="i4") for h in ids])
        nominal=initial[records]
        expanded=large[records]
        smaller=np.where(expanded<33_000_000,expanded,nominal)
        copies=np.concatenate([np.arange(align[h],align[h+1],dtype="i4") for h in ids])
        p0,m0=mask_of(nominal)
        pages_and_masks=[(copies,np.full(len(copies),15,"u4")),(p0,np.full(len(p0),15,"u4")),
                         (p0,m0),mask_of(smaller),mask_of(expanded)]
        for i,(pages,bits) in enumerate(pages_and_masks):
            if i==0:
                first=align[ids]
                lengths=align[ids+1]-first
                slot=np.cumsum(lengths)-lengths
                meta=np.column_stack((first,slot,lengths,np.zeros(len(first)))).astype("<i4")
            else:
                meta=np.ones((len(pages),4),"<i4")
                meta[:,0]=pages
                meta[:,1]=np.arange(len(pages))
            yield j,i,pages,bits,meta


if __name__=="__main__":
    index=order(256)
    epochs=np.zeros((512,5),dtype="i8")
    epochs[index[:,0],index[:,3]]=index[:,5]
    checks=np.empty((512,5,3),dtype="U64")
    hist=np.zeros((512,5,4),dtype="i8")
    commands=np.zeros((512,5),dtype="i8")
    points={0,1,3,17,68,120,179,221,255,256,285,322,415,458,511}
    for i in (0,1,5,8):
        points.update([int(P["pages"][:,i].argmin()),int(P["pages"][:,i].argmax())])
    samples={}
    for j,i,page,mask,cmd in batches():
        cmd[:,3]=epochs[j,i]
        checks[j,i]=[SHA(page),SHA(cmd),SHA(mask)]
        hist[j,i]=np.bincount(np.bitwise_count(mask),minlength=5)[1:]
        commands[j,i]=len(cmd)
        assert checks[j,i,0]==P["page_sha256"][j,[0,1,1,5,8][i]]
        if j in points:
            samples[f"p_{j}_{i}"]=page
            samples[f"m_{j}_{i}"]=mask
    np.savez(V/"references.npz",index=index,hashes=checks,hist=hist,commands=commands,points=sorted(points),**samples)
    print("Independent masks, pages, epochs and command hashes for",len(index),"observations")
    print("Time samples per arm",sorted(points))
    print("Distribution of pages with 1-4 selected rows",hist.sum(0))

"""Train an 8-bit 128- or 224-chunk global BANG PQ and encode the 30M corpus on the GPU."""
import argparse
import json
import struct
from pathlib import Path

import numpy as np

OUT=Path("build/tier30/graph")
DATA=Path("build/laion-ivf/scale/data/30m.f16")
N=30_000_000
D=512
def subspaces(chunks):
    groups={128:[(128,4)],224:[(64,3),(160,2)]}[chunks]
    widths=np.concatenate([np.full(n,d,"i4") for n,d in groups])
    offsets=np.r_[0,np.cumsum(widths)].astype("i4")
    return groups,offsets


def folder(chunks):
    path=OUT if chunks==128 else OUT/f"pq{chunks}"
    path.mkdir(parents=True,exist_ok=True)
    return path


def train(chunks):
    import faiss
    raw=np.memmap(DATA,"<f2","r",shape=(N,D))
    ids=np.sort(np.random.default_rng(631).choice(N,32768,replace=False))
    rows=np.asarray(raw[ids],dtype="<f4")
    faiss.omp_set_num_threads(4)
    dest=folder(chunks)
    groups,sub=subspaces(chunks)
    centers=np.zeros((chunks,256,4),"f4")
    matrix=np.empty((256,D),"f4")
    index=0
    for m,width in groups:
        lo,hi=sub[index],sub[index+m]
        pq=faiss.ProductQuantizer(m*width,m,8)
        pq.cp.niter=14
        pq.train(np.ascontiguousarray(rows[:,lo:hi]))
        part=faiss.vector_to_array(pq.centroids).reshape(m,256,width)
        matrix[:,lo:hi]=part.transpose(1,0,2).reshape(256,m*width)
        centers[index:index+m,:,:width]=part
        index+=m
    sections=[matrix,np.zeros((D,1),"<f4"),sub.astype("u4")[:,None]]
    PIV=dest/"laion_pq_pivots.bin"
    offsets=np.cumsum([40]+[8+a.nbytes for a in sections])
    tmp=PIV.with_suffix(".partial")
    with tmp.open("wb") as f:
        f.write(struct.pack("<II4Q",4,1,*offsets))
        for a in sections:
            f.write(struct.pack("<II",*a.shape))
            a.tofile(f)
    tmp.replace(PIV)
    np.save(dest/"pq-centers.npy",centers)


def encode(M):
    import cupy as cp
    dest=folder(M)
    FINAL=dest/"laion_pq_compressed.bin"
    groups,offsets=subspaces(M)
    if FINAL.exists():
        assert FINAL.stat().st_size==8+N*M
        return
    centers=np.load(dest/"pq-centers.npy")
    raw=np.memmap(DATA,"<f2","r",shape=(N,D))
    tmp=FINAL.with_suffix(".partial")
    if not tmp.exists():
        with tmp.open("wb") as f:
            f.write(struct.pack("<II",N,M))
            f.truncate(8+N*M)
    out=np.memmap(tmp,"u1","r+",offset=8,shape=(N,M))
    state=dest/"pq_progress.json"
    start=json.loads(state.read_text())["done"] if state.exists() else 0
    if not tmp.exists() or tmp.stat().st_size!=8+N*M:
        raise ValueError("Invalid PQ partial output")
    pivots=cp.asarray(centers)
    dev_offsets=cp.asarray(offsets)
    kernel=cp.RawKernel(Path(__file__).with_name("pq_encode.cu").read_text(),"encode")
    size=65536
    gbuf=cp.empty((size,D),"f2")
    coded=cp.empty((size,M),"u1")
    for lo in range(start,N,size):
        count=min(size,N-lo)
        gbuf[:count].set(raw[lo:lo+count])
        kernel((M,(count+127)//128),(256,),(gbuf,pivots,coded,dev_offsets,np.int32(M),np.int32(count)))
        out[lo:lo+count]=coded[:count].get()
        if lo//size%16==15 or lo+count==N:
            out.flush()
            state.with_suffix(".new").write_text(json.dumps(dict(done=lo+count)))
            state.with_suffix(".new").replace(state)
            print("encoded",lo+count,flush=True)
    for i in np.linspace(0,N-1,193,dtype=int):
        v=np.zeros((M,4),"f4")
        at=0
        for m,width in groups:
            v[at:at+m,:width]=raw[i,offsets[at]:offsets[at+m]].reshape(m,width)
            at+=m
        delta=centers-v[:,None,:]
        cost=np.sum(delta*delta,axis=2)
        actual=out[i].astype("i4")
        np.testing.assert_allclose(cost[np.arange(M),actual],cost.min(1),rtol=2e-6,atol=1e-10)
    del out
    tmp.replace(FINAL)
    print("Validated",193*M,"individual code assignments",flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("step",choices=["train","encode"])
    a.add_argument("--chunks",type=int,choices=[128,224],default=128)
    args=a.parse_args()
    {"train":train,"encode":encode}[args.step](args.chunks)

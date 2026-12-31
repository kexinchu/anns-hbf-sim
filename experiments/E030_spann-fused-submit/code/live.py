"""Exercise the normal SPANN CAGRA → rank/pack → GPU SQ → local CQ path."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cupy as cp
import numpy as np
from cuvs.neighbors import cagra
from submit import EXPERIMENTS, FusedSubmit, SOURCE_PATHS
from word_index import build

sys.path.insert(0,str(EXPERIMENTS/"E016_batch-flow/code"))
from bench import BASE, physical_index, q, sq


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    ap.add_argument("--batches",nargs="+",type=int,default=[0,15])
    a=ap.parse_args()
    offsets=np.load(BASE/"directory.npz")["record_offsets"].astype("i4")
    positions,inverse=physical_index(offsets)
    del inverse
    pos=cp.asarray(positions)
    index=build(positions,offsets)
    sq.B=64
    search=sq.Search(BASE,route_only=True)
    params,neighbors,dist=search.configure(35)
    module=cp.RawModule(code="\n".join(p.read_text() for p in [
        *SOURCE_PATHS,EXPERIMENTS/"E011_gpu-delivery/code/transport.cu"]),options=("-std=c++17",))
    rank_heads,pack,complete=[module.get_function(name) for name in ("rank_heads","pack_meta","complete_sq")]
    planner=FusedSubmit(module)
    cap=2*524288
    pages=cp.empty(cap,"i4")
    slot=cp.empty(7_500_000,"i4")
    side=cp.empty(cap,"u4")
    commands=cp.empty((cap,4),"i4")
    bell=cp.zeros(4,"i4")
    epoch=cp.zeros(1,"i4")
    cq=cp.empty((cap,2),"i4")
    counts,off,external=map(cp.asarray,(search.counts,offsets,search.ids))
    meta=cp.empty((64*35,4),"i4")
    rank=cp.empty_like(neighbors)
    keep=cp.empty(neighbors.shape,"u1")
    seed=cp.empty((64,10),"u8")
    ends=cp.empty(64,"i4")
    def submit(indexed):
        search.head_score((5,64),(256,),(search.hvec,search.q,neighbors,np.int32(35),dist))
        rank_heads((64,),(64,),(neighbors,dist,counts,external,rank,keep,seed,epoch))
        pack((1,),(256,),(rank,keep,counts,off,meta,ends))
        if indexed:
            planner.bits.fill(0)
            index.mark(meta,planner.bits)
            planner.finish(pages,slot,side,commands,bell,epoch)
        else:
            planner.enqueue(meta,pos,pages,slot,side,commands,bell,epoch)
        complete((cap//256,),(256,),(commands,bell,cq))
    graphs={}
    search.q.set(q[:64])
    cagra.search(params,search.index,search.q,35,neighbors=neighbors,distances=dist,resources=search.resources)
    for indexed in (False,True):
        submit(indexed)
    cp.cuda.Stream.null.synchronize()
    stream=cp.cuda.Stream(non_blocking=True)
    for indexed in (False,True):
        with stream:
            stream.begin_capture()
            submit(indexed)
            graphs[indexed]=stream.end_capture()
    result=[]
    for batch in a.batches:
        lo=batch*64
        search.q.set(q[lo:lo+64])
        cagra.search(params,search.index,search.q,35,neighbors=neighbors,distances=dist,resources=search.resources)
        golden=None
        for indexed,g in graphs.items():
            g.launch(stream=cp.cuda.Stream.null)
            # The endpoint has already consumed GPU-produced descriptors before
            # the first host readback. The following reads are correctness checks.
            e,n,total,_=bell.get()
            assert 0<n<=cap and total==n and epoch.get()[0]==e
            ordered=np.argsort(dist.get(),axis=1,kind="stable")
            ids=np.take_along_axis(neighbors.get(),ordered,axis=1)
            d=np.take_along_axis(dist.get(),ordered,axis=1)
            bound=d[:,:1]*np.float32(1.8)
            selected=((d<=bound)|(bound<=.1)) & (search.counts[ids]>0)
            np.testing.assert_array_equal(ids,rank.get())
            np.testing.assert_array_equal(selected,keep.get())
            if golden is None:
                heads=np.unique(ids[selected])
                rows=np.unique(np.concatenate([positions[offsets[h]:offsets[h+1]] for h in heads]))
                pg,ind=np.unique(rows>>2,return_index=True)
                masks=np.bitwise_or.reduceat(np.uint32(1)<<(rows&3),ind)
                spans=np.array([0]+[(((i&-i).bit_length()-1)<<3) |
                        (i.bit_length()-(i&-i).bit_length()+1) for i in range(1,16)],"i4")
                golden=(pg,masks,(pg<<5)|spans[masks])
            pg,masks,addresses=golden
            cs=commands[:n].get()
            np.testing.assert_array_equal(pages[:n].get(),pg)
            np.testing.assert_array_equal(side[:n].get(),masks)
            np.testing.assert_array_equal(cs[:,0],addresses)
            np.testing.assert_array_equal(cs[:,1],np.arange(n))
            np.testing.assert_array_equal(cs[:,2],1)
            np.testing.assert_array_equal(cs[:,3],e)
            ack=cq[:n].get()
            np.testing.assert_array_equal(ack[:,0],e)
            np.testing.assert_array_equal(ack[:,1],1)
            result.append(dict(batch=batch,indexed=indexed,pages=int(n),epoch=int(e),
                               live_heads_sha256=digest(ids),desc_address_sha256=digest(cs[:,0]),
                               completions=len(ack)))
        print("verified live batch",batch,"pages",int(n),flush=True)
    with (a.out/"live.json").open("x") as f:
        json.dump(result,f,indent=2)
    search.resources.sync()


if __name__=="__main__":
    main()

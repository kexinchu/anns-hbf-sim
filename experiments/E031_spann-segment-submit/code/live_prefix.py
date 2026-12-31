"""Exercise a live route and a peer CUDA stream observing committed prefixes."""
import argparse
import json
from pathlib import Path
import sys

import cupy as cp
import numpy as np

from segmented import E030, HERE, SOURCE_PATHS, SegmentedSubmit
from word_index import build
sys.path.append(str(E030.parents[1]/'E016_batch-flow/code'))
from bench import BASE, physical_index, q, sq
from cuvs.neighbors import cagra


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    with np.load(BASE/'directory.npz') as d:
        offsets=d['record_offsets'].astype('i4')
    positions,_=physical_index(offsets)
    index=build(positions,offsets)
    sq.B=64
    search=sq.Search(BASE,route_only=True)
    params,neighbors,dist=search.configure(35)
    kernels=cp.RawModule(code='\n'.join(p.read_text() for p in [*SOURCE_PATHS,HERE/'segment.cu',HERE/'watch.cu']),options=('-std=c++17',))
    rank_heads,pack,watch=[kernels.get_function(n) for n in ('rank_heads','pack_meta','watch_prefix')]
    cap=1<<20
    pages,slots,masks,commands=(cp.empty(cap,'i4'),cp.empty(7500000,'i4'),cp.empty(cap,'u4'),cp.empty((cap,4),'i4'))
    bell=cp.zeros(4,'i4')
    epoch=cp.zeros(1,'i4')
    cq=cp.empty((cap,2),'i4')
    meta=cp.empty((2240,4),'i4')
    ranks=cp.empty_like(neighbors); keep=cp.empty(neighbors.shape,'u1')
    ends=cp.empty(64,'i4'); seed=cp.empty((64,10),'u8')
    counts,off,ext=map(cp.asarray,(search.counts,offsets,search.ids))
    grains=json.loads((HERE.parent/'configs/paired.json').read_text())['grains']
    producer=cp.cuda.Stream(non_blocking=True)
    consumer=cp.cuda.Stream(non_blocking=True)
    graphs={}
    for grain in grains:
        plan=SegmentedSubmit(index,cap,grain,kernels)
        with producer:
            producer.begin_capture()
            plan.enqueue(meta,pages,slots,masks,commands,bell,epoch)
            # Validation of the complete local CQ is sequenced after production.
            for s in range(plan.segments):
                plan.consume_sq(s,commands,epoch,cq)
            graph=producer.end_capture()
        graphs[grain]=(plan,graph)
    seq=0
    reports=[]
    for batch in (0,15):
        search.q.set(q[64*batch:64*(batch+1)])
        cagra.search(params,search.index,search.q,35,neighbors=neighbors,distances=dist,resources=search.resources)
        golden=None
        for grain,(plan,graph) in graphs.items():
            seq+=1
            cq.fill(-1)
            seen=cp.full((plan.segments,4),-9,'i4')
            times=cp.zeros(plan.segments,'u8')
            search.head_score((5,64),(256,),(search.hvec,search.q,neighbors,np.int32(35),dist))
            rank_heads((64,),(64,),(neighbors,dist,counts,ext,ranks,keep,seed,epoch))
            pack((1,),(256,),(ranks,keep,counts,off,meta,ends))
            routed=cp.cuda.Event(disable_timing=True);routed.record()
            with consumer:
                consumer.wait_event(routed)
                watch((1,),(1,),(plan.ranges,bell,commands,np.int32(seq),np.int32(grain),
                    np.int32(plan.segments),seen,times))
            producer.wait_event(routed)
            graph.launch(stream=producer)
            producer.synchronize()
            consumer.synchronize()
            e,n,total,_=bell.get()
            assert e==seq and 0<n==total<=cap
            cpu_ranks=np.take_along_axis(neighbors.get(),np.argsort(dist.get(),axis=1,kind='stable'),axis=1)
            np.testing.assert_array_equal(cpu_ranks,ranks.get())
            if golden is None:
                heads=np.unique(cpu_ranks[keep.get().astype(bool)])
                rows=np.unique(np.concatenate([positions[offsets[h]:offsets[h+1]] for h in heads]))
                pg,at=np.unique(rows>>2,return_index=True)
                mask=np.bitwise_or.reduceat(np.uint32(1)<<(rows&3),at)
                golden=pg,mask
            pg,mask=golden
            np.testing.assert_array_equal(pages[:n].get(),pg)
            np.testing.assert_array_equal(masks[:n].get(),mask)
            np.testing.assert_array_equal(cq[:n,0].get(),seq)
            np.testing.assert_array_equal(cq[:n,1].get(),1)
            stops=np.r_[np.arange(grain,n,grain),n] if grain else np.array([n])
            obs=seen.get()[:len(stops)]
            np.testing.assert_array_equal(obs[:,0],1)
            np.testing.assert_array_equal(obs[:,1],stops)
            np.testing.assert_array_equal(obs[:,2],n)
            ts=times.get()[:len(stops)]
            assert np.all(ts[1:]>=ts[:-1])
            early=bool(obs[0,3]!=seq) if len(stops)>1 else False
            reports.append(dict(batch=batch,grain=grain,epoch=seq,pages=int(n),segments=len(stops),
                                saw_first_before_final=early,first_to_last_observation_us=(int(ts[-1])-int(ts[0]))/1000))
        print('live route, local CQ and independent consumer, batch',batch,flush=True)
    assert all(r['saw_first_before_final'] for r in reports if r['segments']>1)
    (args.out/'live.json').write_text(json.dumps(reports,indent=2)+'\n')


if __name__=='__main__':
    main()

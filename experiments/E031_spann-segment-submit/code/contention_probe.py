"""Paired local CUDA read/write interference probe on real search references, outside the model."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

import cupy as cp
import numpy as np

from scores import BASE, HERE, ORACLE, SOURCE_PATHS, TILE_PAGES, CorpusFixture, active, physical_index, q, ranks

HOLD = r'''
extern "C" __global__ void hold_until_enqueued(){
    unsigned long long a,b;
    asm volatile("mov.u64 %0, %%globaltimer;":"=l"(a));
    do { asm volatile("mov.u64 %0, %%globaltimer;":"=l"(b)); } while(b-a<1500000);
}'''


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    with np.load(BASE/'directory.npz') as d:
        offsets=d['record_offsets'].astype('i4')
        page_offsets=d['offsets'].astype('i8')
    positions,inverse=physical_index(offsets)
    kernels=cp.RawModule(code='\n'.join([SOURCE_PATHS[0].read_text(),(HERE/'score_check.cu').read_text(),HOLD]),
                         options=('-std=c++17',))
    rank,hold=[kernels.get_function(n) for n in ('score_tile','hold_until_enqueued')]
    corpus=CorpusFixture(kernels)
    pages=np.memmap(ORACLE/'old.pages.i32','<i4','r')
    with np.load(ORACLE/'trace.npz') as z:
        cuts=z['cuts']
    masks=np.memmap(ORACLE/'masks.u8','u1','r',shape=(6,cuts[-1]))
    widths=np.array([0]+[m.bit_length()-(m&-m).bit_length()+1 for m in range(1,16)])
    scr,copy,dispatch=[cp.cuda.Stream(non_blocking=True) for _ in range(3)]
    anchor,sc_start,sc_end,rx_start,rx_end=[cp.cuda.Event() for _ in range(5)]
    dst=cp.empty(TILE_PAGES*4096,'u1')
    eviction=cp.empty(64<<20,'u1')
    errors=cp.zeros(1,'i4')
    rng=np.random.default_rng(310104)
    all_rows=[]
    with (BASE/'posting.f16.img').open('rb') as fd:
        for batch in (0,15):
            ix=slice(64*batch,64*(batch+1))
            hs=ranks[ix][active[ix]]
            owners=np.nonzero(active[ix])[0]
            cpu_phys=np.concatenate([positions[offsets[h]:offsets[h+1]] for h in hs])
            rows_per=np.diff(offsets)[hs]
            pg=pages[cuts[batch]:cuts[batch+1]]
            canon=np.full(7500000,-1,'i4')
            canon[pg]=np.arange(len(pg),dtype='i4')
            slot=cp.asarray(canon)
            corpus.backing.fill(0)
            corpus.load(fd.fileno(),hs,page_offsets,offsets,positions,inverse,slot)
            # Score all uses of the first 65536 pages, while the copy engine writes
            # the byte volume for the next 65536 ranges into a disjoint allocation.
            selected=np.flatnonzero(canon[cpu_phys>>2]<TILE_PAGES)
            physical=cp.asarray(cpu_phys[selected])
            owners=cp.asarray(np.repeat(owners.astype('u1'),rows_per)[selected])
            order=cp.arange(len(selected),dtype='i4')
            output=cp.empty(len(selected),'f4')
            query=cp.asarray(q[64*batch:64*(batch+1)])
            next_masks=masks[0,cuts[batch]+TILE_PAGES:cuts[batch]+2*TILE_PAGES]
            first=np.array([0]+[(m&-m).bit_length()-1 for m in range(1,16)])[next_masks]
            valid=(np.arange(4)>=first[:,None]) & (np.arange(4)<(first+widths[next_masks])[:,None])
            source_rows=TILE_PAGES*4+np.flatnonzero(valid)
            src=cp.ascontiguousarray(corpus.backing.reshape(-1,1024)[cp.asarray(source_rows)])
            nbytes=src.nbytes
            assert nbytes==int(widths[next_masks].sum())*1024
            def score():
                rank(((len(selected)+7)//8,),(256,),(corpus.backing,physical,order,slot,owners,query,
                         np.int32(0),np.int32(TILE_PAGES),np.int32(len(selected)),output,errors))
            def write():
                cp.cuda.runtime.memcpyAsync(dst.data.ptr,src.data.ptr,nbytes,
                                            cp.cuda.runtime.memcpyDeviceToDevice,copy.ptr)
            score()
            reference=output.get().view('u4')
            assert np.isfinite(reference.view('f4')).all()
            for trial in range(-2,11):
                for mode in rng.permutation(['score','copy','joint']):
                    eviction.fill(43)
                    cp.cuda.Stream.null.synchronize()
                    with dispatch:
                        hold((1,),(1,),())
                        anchor.record()
                    if mode!='copy':
                        with scr:
                            scr.wait_event(anchor); sc_start.record(); score(); sc_end.record()
                    if mode!='score':
                        with copy:
                            copy.wait_event(anchor); rx_start.record(); write(); rx_end.record()
                    scr.synchronize(); copy.synchronize()
                    ts=lambda x:1000*float(cp.cuda.get_elapsed_time(anchor,x))
                    a,b=(ts(sc_start),ts(sc_end)) if mode!='copy' else (0.,0.)
                    u,v=(ts(rx_start),ts(rx_end)) if mode!='score' else (0.,0.)
                    if mode!='copy':
                        np.testing.assert_array_equal(output.get().view('u4'),reference)
                    if trial>=0:
                        all_rows.append(dict(batch=batch,trial=trial,mode=mode,refs=len(selected),
                            rx_bytes=nbytes,score_us=b-a,copy_us=v-u,overlap_us=max(0,min(v,b)-max(u,a))))
            assert errors.get()[0]==0 and cp.array_equal(dst[:nbytes],src.ravel()).item()
            print('probe batch',batch,'references',len(selected),'D2D bytes',nbytes,flush=True)
    with (args.out/'probe.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(all_rows[0]));writer.writeheader();writer.writerows(all_rows)
    results=[]
    for batch in (0,15):
        samples={(r['trial'],r['mode']):r for r in all_rows if r['batch']==batch}
        ms=lambda mode,field:median(samples[t,mode][field] for t in range(11))
        diff=median(samples[t,'joint']['score_us']-samples[t,'score']['score_us'] for t in range(11))
        results.append(dict(batch=batch,solo_score_us=ms('score','score_us'),joint_score_us=ms('joint','score_us'),
                            paired_penalty_us=diff,overlap_us=ms('joint','overlap_us'),
                            isolated_copy_us=ms('copy','copy_us'),scope='4060 local D2D traffic; two batches, first tile'))
    (args.out/'probe.json').write_text(json.dumps(results,indent=2)+'\n')
    print(results,flush=True)


if __name__=='__main__':
    main()

"""Verify every candidate FP32 distance and ordered top-10 on the frozen LAION workload."""
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import cupy as cp
import numpy as np

HERE = Path(__file__).resolve().parent
EXPS = HERE.parents[1]
sys.path.append(str(EXPS/'E030_spann-fused-submit/code'))
sys.path.append(str(EXPS/'E016_batch-flow/code'))
from bench import BASE, active, answers, physical_index, q, ranks
from submit import N_META, SOURCE_PATHS
from word_index import build
from segmented import SegmentedSubmit, module as producer_module

CAP = 1<<20
TILE_PAGES = 65536
GRAINS = json.loads((HERE.parent/'configs/paired.json').read_text())['grains']
ORACLE = EXPS/'E025_shared-page/results/gpu-001/raw'


def digest(a):
    return sha256(np.ascontiguousarray(a)).hexdigest()


class CorpusFixture:
    def __init__(self,kernels):
        self.stage = kernels.get_function('stage_records')
        self.disk = np.empty(48<<20,'u1')
        self.positions = np.empty(65536,'i4')
        self.buf = cp.empty(self.disk.shape,"u1")
        self.pos = cp.empty(self.positions.shape,"i4")
        self.plan = cp.empty((128,4),'i4')
        self.written = cp.empty(937500,'u4')
        self.backing = cp.empty(CAP*4096,'u1')

    def written_count(self):
        return int(np.bitwise_count(self.written.get()).sum())

    def source_tile(self,base,count):
        return self.backing,0,CAP

    def load(self, fd, heads, page_offset, offsets, all_positions, inverse, canonical):
        self.written.fill(0)
        plans=[]
        used=0
        nrows=0
        def flush():
            if not plans:
                return
            self.buf[:used].set(self.disk[:used])
            self.pos[:nrows].set(self.positions[:nrows])
            self.plan[:len(plans)].set(np.asarray(plans,'i4'))
            self.stage((len(plans),),(256,),(self.buf,self.plan,self.pos,canonical,self.written,self.backing))
            cp.cuda.Stream.null.synchronize()
        for h in np.unique(heads):
            start,end = offsets[h:h+2]
            n = int(end-start)
            size = int(page_offset[h+1]-page_offset[h])*4096
            if used+size>len(self.disk) or len(plans)==len(self.plan) or nrows+n>len(self.positions):
                flush()
                plans.clear()
                used=nrows=0
            data=os.pread(fd,size,int(page_offset[h])*4096)
            assert len(data)==size and used+size<=len(self.disk) and nrows+n<=len(self.positions)
            positions=all_positions[start:end]
            ids=np.ndarray(n,'<u4',data,strides=(1028,))
            np.testing.assert_array_equal(ids,inverse[positions])
            self.disk[used:used+size]=np.frombuffer(data,'u1')
            self.positions[nrows:nrows+n]=positions
            plans.append((used//4096,n,nrows,0))
            used+=size
            nrows+=n
        flush()


def run(args, grains=GRAINS, prologue="", media_index=None, check_batch=None,
        fixture_factory=CorpusFixture, tile_pages=TILE_PAGES):
    with np.load(BASE/'directory.npz') as z:
        offsets=z['record_offsets'].astype('i4')
        page_offsets=z['offsets'].astype('i8')
    positions,inverse=physical_index(offsets)
    idx=build(positions,offsets)
    module=cp.RawModule(code=prologue+'\n'+'\n'.join(p.read_text() for p in [SOURCE_PATHS[0],HERE/'score_check.cu']),
                        options=('-std=c++17',))
    receive,score=[module.get_function(n) for n in ('receive_rows','score_tile')]
    fixture=fixture_factory(module)
    returned=cp.empty(tile_pages*4096,'u1')
    pages,slots,masks,sq,bell,epoch=(cp.empty(CAP,'i4'),cp.empty(7500000,'i4'),cp.empty(CAP,'u4'),
        cp.empty((CAP,4),'i4'),cp.empty(4,'i4'),cp.empty(1,'i4'))
    kernels=producer_module(prologue)
    plans={g:SegmentedSubmit(idx,CAP,g,kernels) for g in grains}
    error=cp.zeros(1,'i4')
    all_pg=np.memmap(ORACLE/'old.pages.i32','<i4','r')
    with np.load(ORACLE/'trace.npz') as z:
        keys=z['keys'][:,0]
        cuts=z['cuts']
    best={}
    peak=0
    with (BASE/'posting.f16.img').open('rb') as source, (args.out/'scores.csv').open('x',newline='') as outf:
        wr=csv.writer(outf)
        wr.writerow('batch grain queries records pages epoch distance_sha256 top_sha256'.split())
        for b in ([0] if args.smoke else range(32)):
            ix=slice(b*64,b*64+64)
            heads=ranks[ix][active[ix]]
            owners=np.nonzero(active[ix])[0]
            selected_counts=np.diff(offsets)[heads]
            meta=np.zeros((N_META,4),'i4')
            meta[:len(heads)]=np.column_stack((np.zeros(len(heads)),selected_counts,owners,offsets[heads]))
            dm=cp.asarray(meta)
            phys=np.concatenate([positions[offsets[h]:offsets[h+1]] for h in heads])
            lane=np.repeat(owners.astype('u1'),selected_counts)
            ends=np.searchsorted(lane,np.arange(65))
            pg=all_pg[cuts[b]:cuts[b+1]]
            canon=np.full(7500000,-1,'i4')
            canon[pg]=np.arange(len(pg),dtype='i4')
            can_dev=cp.asarray(canon)
            fixture.load(source.fileno(),heads,page_offsets,offsets,positions,inverse,can_dev)
            media_dev=can_dev if media_index is None else cp.asarray(media_index(pg))
            assert fixture.written_count()==len(np.unique(phys))
            bins=canon[phys>>2]//tile_pages
            assert bins.min()>=0
            order=np.argsort(bins,kind='stable').astype('i4')
            bounds=np.r_[0,np.cumsum(np.bincount(bins,minlength=(len(pg)+tile_pages-1)//tile_pages))]
            dev_order,dev_phys,dev_lane=map(cp.asarray,(order,phys,lane))
            queries=cp.asarray(q[(b%16)*64:(b%16+1)*64])
            dist=cp.empty(len(phys),'f4')
            reference=None
            external=inverse[phys].astype('u8')
            for g,p in plans.items():
                e=(b+1)*100+(grains.index(g)+1)
                epoch.fill(e)
                dist.fill(cp.nan)
                error.fill(0)
                def consume(ordinal,ranges,commands,current_epoch):
                    width=g or CAP
                    first=ordinal*width
                    for base in range(first,min(len(pg),first+width),tile_pages):
                        count=min(tile_pages,len(pg)-base)
                        tile=base//tile_pages
                        a,z=map(int,bounds[tile:tile+2])
                        returned[:count*4096].fill(0xff)  # Unreturned FP16 row reads as a NaN.
                        backing,source_base,source_count=fixture.source_tile(base,count)
                        receive(((count+7)//8,),(256,),(commands,ranges,np.int32(ordinal),np.int32(e),
                            np.int32(base),np.int32(count),media_dev,backing,returned,error,
                            np.int32(source_base),np.int32(source_count)))
                        if z>a:
                            score(((z-a+7)//8,),(256,),(returned,dev_phys,dev_order[a:z],slots,dev_lane,queries,
                                np.int32(base),np.int32(count),np.int32(z-a),dist,error))
                p.enqueue(dm,pages,slots,masks,sq,bell,epoch,on_release=consume)
                measured=dist.get()
                assert error.get()[0]==0 and np.isfinite(measured).all()
                bits=measured.view('u4')
                if reference is None:
                    reference=bits.copy()
                else:
                    np.testing.assert_array_equal(bits,reference)
                values=(bits.astype('u8')<<32)|external
                top=np.vstack([np.unique(np.r_[keys[b,0,i],values[ends[i]:ends[i+1]]])[:10] for i in range(64)])
                np.testing.assert_array_equal(top,keys[b,-1])
                np.testing.assert_array_equal(top.astype('i4'),answers[ix])
                best[f'b{b}_g{g}']=top
                score_hash,top_hash=digest(bits),digest(top)
                if check_batch is not None:
                    check_batch(b,g,pg,sq[:len(pg)].get(),e,score_hash,top_hash)
                wr.writerow((b,g,64,len(phys),len(pg),e,score_hash,top_hash))
            outf.flush()
            free,total=cp.cuda.runtime.memGetInfo()
            peak=max(peak,total-free)
            assert peak<=7<<30, peak
            print('verified real returns and candidate scores for batch',b,len(phys),'peak bytes',peak,flush=True)
            cp.get_default_memory_pool().free_all_blocks()
    np.savez_compressed(args.out/'keys.npz',**best)
    (args.out/'scores.json').write_text(json.dumps(dict(peak_bytes=peak,grains=grains,batches=len(best)//len(grains)))+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--smoke',action='store_true')
    run(parser.parse_args())

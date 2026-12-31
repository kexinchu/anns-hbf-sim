"""Measure native and split routes, publish deduplicated pages and score fixed p35 results."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns
from tempfile import TemporaryDirectory
import numpy as np
import cupy as cp
import cuvs

HERE=Path(__file__).resolve().parent
FRONTIER=HERE.parents[1]/"laion-ivf-rabitq/tier-frontier"
sys.path.insert(0,str(FRONTIER))
from spann30_query import Search, LIMIT


BASE=Path("build/tier30/spann")
LAYOUT=Path("experiments/E004_single-copy-layout/results/layout-001/raw")
CFG=json.loads((HERE.parent/"configs/grid.json").read_text())
N=CFG["rows"]
sync=cp.cuda.Stream.null.synchronize


def physical_index(offset):
    ids=np.fromfile(BASE/"posting_ids.i32","<i4")
    signatures=np.full(N,2**51-1,dtype="u8")
    for h in reversed(range(len(offset)-1)):
        m=ids[offset[h]:offset[h+1]]
        signatures[m]=(signatures[m]>>17)|(h<<34)
    inverse=np.argsort(signatures,kind="stable").astype("i4")
    slot=np.empty_like(inverse)
    slot[inverse]=np.arange(N,dtype="i4")
    digest=sha256(slot.tobytes()).hexdigest()
    assert digest==json.loads((LAYOUT/"input-sha256.json").read_text())["tuple-slot"]
    pos=slot[ids]
    assert np.array_equal(inverse[pos],ids)
    print("E004 mapping matched",digest,flush=True)
    return pos,inverse


import spann30_query as sq
import gc
from time import perf_counter_ns as tick
P=35
BMAX=64
rng=np.random.default_rng(CFG['seed'])
st=np.load(BASE/'staged/p35.npz')
ranks=st['selected_heads']
active=st['active']
answers=st['answers']
q=np.load('build/laion-ivf/graph-v1/query.npy')[:1024]
truth=np.load('build/laion-ivf/scale/data/30m.gt.npy')[256:1280]
assert np.array_equal(answers[:1024],answers[1024:])
def mem():
    free,total=cp.cuda.runtime.memGetInfo()
    assert total-free<=LIMIT,(total-free,LIMIT)
    return total-free

class Bench:
    def __init__(self):
        self.s=sq.Search(BASE,route_only=True)
        self.fd=os.open(BASE/'posting.f16.img',os.O_RDONLY)
        self.off=np.load(BASE/'directory.npz')['record_offsets'].astype('i4')
        self.pp,inv=physical_index(self.off)
        self.pos,self.inv=cp.asarray(self.pp),cp.asarray(inv)
        src='\n'.join(p.read_text() for p in [FRONTIER/'spann30_query.cu',HERE.parents[1]/'E008_gpu-single-copy/code/layout.cu',HERE.parents[1]/'E011_gpu-delivery/code/transport.cu',HERE/'append.cu'])
        mod=cp.RawModule(code=src,options=('-std=c++17',))
        for name in 'mark_pages count_words scan_blocks emit_pages stage_payload indirect_top make_sq ring_doorbell complete_sq consume_cq novel advance suffix_sq'.split():
            setattr(self,name,mod.get_function(name))
        self.query=cp.empty((BMAX,512),'f4')
        self.result=cp.empty((BMAX,10),'i4')
        self.dist=cp.empty((BMAX,P),'f4')
        self.routes={}
        for b in CFG['batch']:
            sq.B=b
            self.s.configs={}
            self.routes[b]=(cp.empty((b,512),'f4'),self.s.configure(P))
        self.s.configs={}
        self.bits=cp.empty((2,234375),'u4')
        self.local=cp.empty(234375,'i4')
        self.sums=cp.empty((2,917),'i4')
        self.slot=cp.empty(7500000,'i4')
        lim=CFG['slot_limit']
        self.pages=cp.empty(lim,'i4')
        self.sq=cp.empty((lim,4),'i4')
        self.cq=cp.empty((lim,2),'i4')
        self.bell=cp.empty((2,4),'i4')
        self.ack=cp.empty(1,'i4')
        self.epoch=0
        self.landed=cp.empty(lim*4096,'u1')
        self.written=cp.empty(30000000,'i4')
        self.device=cp.empty(512<<20,'u1')
        self.pinned=np.frombuffer(cp.cuda.alloc_pinned_memory(self.device.size),'u1')
        self.cold=cp.empty(64<<20,'u1')
        self.loaded=None
        self.slot.fill(-1)
        self.landed.fill(0)
        self.written.fill(0)
        sync()
        print('setup GPU bytes',mem(),flush=True)

    def prepare(self,base,rep):
        # Staging only. One fixture shard has at most eight queries.
        self.images={}
        self.loaded=None
        # Prefetch the local test fixture before any GPU timing in this group.
        ix=slice(rep*1024+base,rep*1024+base+64)
        off=self.s.offsets
        for k in np.unique(ranks[ix][active[ix]]):
            os.posix_fadvise(self.fd,int(off[k])*4096,int(off[k+1]-off[k])*4096,os.POSIX_FADV_WILLNEED)
        for lo in range(base,base+64,8):
            i=slice(rep*1024+lo,rep*1024+lo+8)
            keys=np.unique(ranks[i][active[i]])
            off=self.s.offsets
            lens=off[keys+1]-off[keys]
            dest=np.cumsum(np.r_[0,lens],dtype='i4')
            assert int(dest[-1])*4096<=len(self.device),dest[-1]
            host=np.empty(int(dest[-1])*4096,'u1')
            for h,l,k in zip(keys,lens,dest):
                n=int(l)*4096
                a=int(k)*4096
                assert os.preadv(self.fd,[host[a:a+n]],int(off[h])*4096)==n
            self.images[lo]=(keys,dest,host)
    def route(self,lo,b):
        sq.B=b
        self.s.q,config=self.routes[b]
        self.s.configs[P]=config
        return self.s.route(q[lo:lo+b],P)
    def run(self,lo,b,rep,split):
        idx=slice(rep*1024+lo,rep*1024+lo+b)
        rank=ranks[idx]
        mask=active[idx]
        h=rank[mask]
        counts=self.s.counts[h]
        owner=np.broadcast_to(np.arange(b,dtype='i4')[:,None],mask.shape)[mask]
        ends=np.cumsum((counts+63)//64,dtype='i4')
        perq=np.cumsum(mask.sum(1),dtype='i4')
        self.query[:b].set(q[lo:lo+b])
        self.s.head_score((5,b),(256,),(self.s.hvec,self.query,cp.asarray(rank),np.int32(P),self.dist))
        top=(self.dist[:b,:10].get().copy().view('u4').astype('u8')<<32)|self.s.ids[rank[:,:10]]
        self.epoch+=1
        epoch=np.int32(self.epoch)
        parts=2 if split else 1
        half=b//parts
        chunks=[0,int(perq[half-1]),len(h)]
        gm=cp.empty((len(h),4),'i4')
        times=np.zeros((2,3))
        routes=[]
        # Real CAGRA calls supply the cost. Use a group's frozen heads only
        # after routing that group, keeping identical ordered Top-10.
        for j in range(parts):
            a,z=chunks[j:j+2]
            r=self.route(lo+j*half,half)
            t0=tick()
            meta=np.empty((z-a,4),'i4')
            meta[:,0]=0
            meta[:,1],meta[:,2],meta[:,3]=counts[a:z],owner[a:z],self.off[h[a:z]]
            dest=gm[a:z]
            dest.set(meta)
            bits=self.bits[j]
            bits.fill(0)
            self.mark_pages((z-a,),(256,),(dest,self.pos,bits))
            if j: self.novel((916,),(256,),(bits,self.bits[0]))
            sums=self.sums[j]
            self.count_words((916,),(256,),(bits,self.local,sums))
            self.scan_blocks((1,),(1024,),(sums,))
            if j: self.advance((1,),(1024,),(sums,self.sums[0,916:]))
            self.emit_pages((916,),(256,),(bits,self.local,sums,self.pages,self.slot))
            size=sums[916:]
            grid=(min(int(counts[a:z].sum()),len(self.pages))+255)//256
            sync()
            t1=tick()
            if j: self.suffix_sq((grid,),(256,),(self.pages,size,self.sums[0,916:],self.sq,epoch))
            else: self.make_sq((grid,),(256,),(self.pages,size,self.sq,np.int32(0),self.sq,epoch))
            self.ring_doorbell((1,),(1,),(size,np.int32(0),self.bell[j],epoch))
            sync()
            times[j]=r['route_ms'],(t1-t0)*1e-6,(tick()-t1)*1e-6
            routes.append(r)
        num=self.bell[:parts].get()
        n=int(num[-1,2])
        first=int(num[0,2])
        assert n<=len(self.pages) and n>=first>0 and np.all(num[:,0]==epoch)
        pages=self.pages[:n].get()
        # Source correct FP16 payload without charging disk or PCIe time.
        self.written.fill(0)
        for group in range(lo//8*8,lo+b,8):
            keys,dest,host=self.images[group]
            if self.loaded!=group:
                self.pinned[:len(host)]=host
                self.device[:len(host)].set(self.pinned[:len(host)])
                sync()
                self.loaded=group
            hs=h[((owner+lo)>=group)&((owner+lo)<group+8)]
            source_meta=np.column_stack((dest[np.searchsorted(keys,hs)],self.s.counts[hs],np.zeros(len(hs),'i4'),self.off[hs])).astype('i4')
            self.stage_payload((len(hs),),(256,),(self.device,cp.asarray(source_meta),self.pos,self.slot,self.landed,self.written))
        self.cold.fill(self.epoch%251)
        grid=(min(int(counts.sum()),len(self.pages))+255)//256
        sync()
        t0=tick()
        self.ack.fill(0)
        self.complete_sq((grid,),(256,),(self.sq,self.bell[parts-1],self.cq))
        self.consume_cq((grid,),(256,),(self.cq,self.bell[parts-1],self.ack,epoch))
        ack=self.ack.get()
        t1=tick()
        ge,gq,gk=cp.asarray(ends),cp.asarray(perq),cp.asarray(top)
        t=int(ends[-1])
        best=cp.empty((len(h),10),'u8')
        partial=cp.empty((t,10),'u8')
        self.indirect_top((t,),(256,),(self.landed,self.query,gm,ge,np.int32(len(h)),partial,self.pos,self.inv,self.slot))
        self.s.list_top((len(h),),(128,),(partial,ge,best))
        self.s.batch_top((b,),(128,),(best,gq,gk,self.result))
        ans=self.result[:b].get()
        t2=tick()
        peak=mem()
        assert int(ack[0])==n and np.array_equal(ans,answers[idx]),(lo,b,rep,split,ack,n)
        assert np.all(np.diff(pages[:first])>0) and np.all(np.diff(pages[first:])>0)
        cmd=self.sq[:n].get()
        assert (cmd[:,0]==pages).all() and (cmd[:,1]==np.arange(n)).all() and (cmd[:,2]==1).all() and (cmd[:,3]==epoch).all()
        got=np.concatenate([r['rank'] for r in routes])
        ma=np.concatenate([r['active'] for r in routes])
        diff=sum(not np.array_equal(np.sort(a[m]),np.sort(g[l])) for a,m,g,l in zip(rank,mask,got,ma))
        hits=(ans[:,:,None]==truth[lo:lo+b,None,:]).any(-1).sum()
        return [rep,lo,b,split,*times.ravel(),(t1-t0)*1e-6,(t2-t1)*1e-6,first,n,len(h),int(counts.sum()),hits,diff,peak,self.epoch],pages,ans,got,ma

def main(out,smoke):
    print('versions',cp.__version__,np.__version__,cuvs.__version__,cp.cuda.runtime.runtimeGetVersion(),flush=True)
    b=Bench()
    trace=[];ans=[];heads=[];masks=[]
    save=out/'pages.i32'
    bases=rng.permutation(np.arange(0,1024,64)) if not smoke else [0]
    with save.open('xb') as pages:
        for ig,base in enumerate(bases):
            base=int(base)
            sizes=list(map(int,rng.permutation(CFG['batch'])))
            for rep in range(2):
                b.prepare(base,rep)
                for size in sizes[::(-1 if rep else 1)]:
                    pieces=list(range(base,base+64,size))
                    if smoke: pieces=pieces[:1]
                    for jj,lo in enumerate(pieces):
                        paths=([0,1] if size>1 else [0])[::(-1 if ((lo//size+rep)%2) else 1)]
                        for split in paths:
                            if ig==0 and jj==0 and rep==0: b.run(lo,size,rep,split)
                            row,p,z,g,m=b.run(lo,size,rep,split)
                            if not split:
                                canon=p
                                off=b.off
                                ix=slice(rep*1024+lo,rep*1024+lo+size)
                                ids=np.unique(np.concatenate([b.pp[off[k]:off[k+1]] for k in np.unique(ranks[ix][active[ix]])]))
                                assert np.array_equal(np.unique(ids//4),p)
                                distinct=len(ids)
                            else: alt=p
                            trace.append(row+[pages.tell()//4,0])
                            p.tofile(pages)
                            ans.append(z);heads.append(g);masks.append(m)
                        if size>1: assert np.array_equal(np.sort(alt),canon)
                        for j in range(len(paths)): trace[-j-1][-1]=distinct
                    if smoke: print('B',size,'rep',rep,'peak',trace[-1][-4],flush=True)
            print('group',ig+1,'of',len(bases),'query',base,'observations',len(trace),'peak',max(a[18] for a in trace),flush=True)
    np.savez_compressed(out/'trace.npz',data=trace,answer=np.concatenate(ans),live_heads=np.concatenate(heads),live_active=np.concatenate(masks),
        columns='rep lo b split route1 map1 sq1 route2 map2 sq2 cq score first n lists records hits diff peak epoch offset distinct'.split(),
        fixed_buffers=[b.landed.nbytes,b.device.nbytes,b.written.nbytes,b.cold.nbytes])
    os.close(b.fd)
    del b
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()
if __name__=='__main__': main(Path(sys.argv[1]),'--smoke' in sys.argv)

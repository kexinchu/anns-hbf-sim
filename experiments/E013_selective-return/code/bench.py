"""Time physical page construction plus gather on the same routed B4 batches as E004."""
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
CFG=json.loads((HERE.parent/"configs/paired.json").read_text())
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


import ctypes
import subprocess
sys.path.insert(0,str(HERE.parents[1]/"E010_partial-layout/code"))
from partial import plans, apply_plan
from time import perf_counter_ns as timer
ARMS=["full","single","mask0","mask10","mask20"]
U=cp.cuda.Stream.null
ALIGNED=HERE.parents[1]/"E009_aligned-replica"
SOURCE=HERE.parents[1]/"E008_gpu-single-copy"


def create_engine(temp):
    lib=str(Path(temp)/"sink.so")
    subprocess.run(["g++","-O3","-std=c++17","-fPIC","-shared","-I",str(FRONTIER),
                    str(HERE/"sink.cpp"),"-o",lib],check=True)
    fn=ctypes.CDLL(lib).deliver
    fn.restype=ctypes.c_longlong
    fn.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_ulonglong,ctypes.c_void_p]
    return fn


def bitmap_source():
    # 320 threads * 1024 blocks covers 9 million pages with one block scan.
    s=(SOURCE/"code/layout.cu").read_text()
    s=s[:s.index("constexpr int LAYOUT_WORDS")]+s[s.index('extern "C"'):]
    return (s.replace("int* local, int* sums)","int* local, int* sums,int words)")
              .replace("scan_blocks(int* sums)","scan_blocks(int* sums,int blocks)")
              .replace("int* pages, int* slot)","int* pages, int* slot,int words)")
              .replace("LAYOUT_WORDS","words").replace("LAYOUT_BLOCKS","blocks"))


class Bench:
    def __init__(self):
        self.s=Search(BASE,resident_fixture=True)
        self.off=np.load(BASE/"directory.npz")["record_offsets"].astype("i4")
        self.ids=cp.asarray(np.fromfile(BASE/"posting_ids.i32","<i4"))
        pos,inv=physical_index(self.off)
        selected=plans(pos,self.off,6000000)["singleton"]
        self.maps=[None]
        for pct in CFG["replica_percent"]:
            pp,ii=apply_plan(pos,inv,selected[:N*pct//100]) if pct else (pos,inv)
            self.maps.append((pp,cp.asarray(pp),cp.asarray(ii)))
            print("index",pct,len(ii),sha256(pp.view("u1")).hexdigest(),flush=True)
        self.maps.insert(2,self.maps[1])
        src="\n".join([(FRONTIER/"spann30_query.cu").read_text(),bitmap_source(),
             (ALIGNED/"code/align.cu").read_text(),(HERE.parents[1]/"E011_gpu-delivery/code/transport.cu").read_text(),(HERE/"select.cu").read_text()])
        mod=cp.RawModule(code=src,options=("-std=c++17",))
        for name in ("mask_rows","write_selected","copy_selected","aligned_top","stage_aligned","mark_pages","count_words","scan_blocks",
                     "emit_pages","stage_payload","indirect_top","make_sq","ring_doorbell",
                     "receive_rate","complete_sq","consume_cq"):
            setattr(self,name,mod.get_function(name))
        self.bits=cp.empty(281250,"u4")
        self.local=cp.empty(281250,"i4")
        self.sums=cp.empty(1025,"i4")
        self.slot=cp.empty(9000000,"i4")
        self.written=cp.empty(36000000,"i4")
        self.dist=cp.empty((4,35),"f4")
        self.limit=131072
        self.pages=cp.empty(self.limit,"i4")
        self.mask=cp.empty(self.limit,"u4")
        self.sq=cp.empty((self.limit,4),"i4")
        self.cq=cp.empty((self.limit,2),"i4")
        self.bell=cp.empty(4,"i4")
        self.ack=cp.empty(1,"i4")
        self.epoch=0
        self.source=cp.empty(self.limit*4096,"u1")
        self.landed=cp.empty_like(self.source)
        self.events=[cp.cuda.Event() for _ in range(CFG["sink_repeats"]+2)]
        self.sizes=(self.s.counts+3)//4
        self.aligned=np.cumsum(np.r_[0,self.sizes],dtype="i4")
        assert np.array_equal(self.aligned,aligned_ref["offsets"])

    def routed(self,i,keys,dest):
        # Reuse the saved ordered head set, including unique heads/inverse and slots
        # normally computed by the archived route. Neither arm sees truth here.
        s=self.s
        rank=ranks[i]
        mask=active[i]
        h=rank[mask]
        unique,first,rev=np.unique(h,return_index=True,return_inverse=True)
        assert np.array_equal(keys[np.searchsorted(keys,h)],h)
        lo=int(rows[i,1])
        s.q.set(query[lo:lo+4])
        s.head_score((5,4),(256,),(s.hvec,s.q,cp.asarray(rank),np.int32(35),self.dist))
        top=(self.dist.get()[:,:10].copy().view("u4").astype("u8")<<32)|s.ids[rank[:,:10]]
        counts=s.counts[h]
        ends=np.cumsum((counts+63)//64,dtype="i4")
        owners=np.broadcast_to(np.arange(4,dtype="i4")[:,None],rank.shape)[mask]
        per_query=np.cumsum(mask.sum(1),dtype="i4")
        fixture=dest[np.searchsorted(keys,h)]
        # As in Search.route the aligned list offsets are part of routing,
        # which already paid the prefix sum. Use the actual aligned sizes here.
        alloc=np.cumsum(np.r_[0,self.sizes[unique]],dtype="i4")
        return h,unique,first,rev,counts,owners,fixture,ends,per_query,top,alloc

    def prep(self,arm,plan):
        h,u,first,rev,count,owner,fixture,*_=plan
        meta=np.column_stack((fixture,count,owner,self.off[h])).astype("i4")
        # Materialize only the referenced values. Unreferenced page slots are
        # zero-padded, but all 4096 bytes are transferred and charged.
        if arm:
            pp,pos,inv=self.maps[arm]
            pages=np.unique(np.concatenate([pp[self.off[k]:self.off[k+1]] for k in u])//4)
        else:
            pages=np.concatenate([np.arange(self.aligned[k],self.aligned[k+1],dtype="i4") for k in u])
        n=len(pages)
        assert n<=self.limit and n>0 and pages.dtype==np.int32
        self.source[:n*4096].fill(0)
        if arm:
            self.slot[cp.asarray(pages)]=cp.arange(n,dtype="i4")
            self.written.fill(0)
            self.stage_payload((len(h),),(256,),(self.s.device,cp.asarray(meta),pos,self.slot,self.source,self.written))
        else:
            target=np.cumsum(np.r_[0,self.sizes[u]],dtype="i4")[:-1]
            self.stage_aligned((len(u),),(256,),(self.s.device,cp.asarray(meta[first]),cp.asarray(target),self.source))
        self.slot.fill(-1)
        self.pages.fill(-1)
        self.sums.fill(-1)
        self.written.fill(0)
        sync()
        return pages

    def transfer(self,n,epoch,masked):
        # Time an isolated one-write sink and a real, full-byte second device copy.
        # Only the latter supplies data to scoring. It replaces, not supplements,
        # fixture I/O and is charged separately in the bounced path.
        event=self.events
        event[0].record()
        for k in range(CFG["sink_repeats"]):
            if masked:
                self.write_selected((n,),(256,),(self.landed,self.mask,np.uint32(epoch*17+k)))
            else:
                self.receive_rate((n,),(256,),(self.landed,np.uint32(epoch*17+k)))
            event[k+1].record()
        if masked:
            self.copy_selected((n,),(256,),(self.landed,self.source,self.mask))
        else:
            cp.cuda.runtime.memcpyAsync(self.landed.data.ptr,self.source.data.ptr,n*4096,
                cp.cuda.runtime.memcpyDeviceToDevice,U.ptr)
        event[-1].record()
        event[-1].synchronize()

    def timed(self,arm,plan,n):
        h,u,first,rev,count,owner,fixture,ends,per_query,top,alloc=plan
        self.epoch+=1
        epoch=np.int32(self.epoch)
        s=self.s
        if arm:
            pp,pos,inv=self.maps[arm]
            words=np.int32((len(inv)//4+31)//32)
            blocks=np.int32((int(words)+319)//320)
            assert blocks<1024
        begin=timer()
        meta=np.empty((len(h),4),"i4")
        meta[:,1],meta[:,2],meta[:,3]=count,owner,self.off[h]
        if arm:
            meta[:,0]=0
            gm=cp.asarray(meta)
            self.bits[:int(words)].fill(0)
            self.mark_pages((len(h),),(256,),(gm,pos,self.bits))
            self.count_words((int(blocks),),(320,),(self.bits,self.local,self.sums,words))
            self.scan_blocks((1,),(1024,),(self.sums,blocks))
            self.emit_pages((int(blocks),),(320,),(self.bits,self.local,self.sums,self.pages,self.slot,words))
            size=self.sums[int(blocks):int(blocks)+1]
            # Use logical membership count as a safe launch bound, not the
            # offline unique-page count. The GPU reads its actual count.
            nr=np.int32(0)
            ranges=self.sq
            grid=(min(int(count.sum()),self.limit)+255)//256
        else:
            # Aligned target offsets are produced in the common routing stage.
            meta[:,0]=alloc[rev]
            gm=cp.asarray(meta)
            size=self.sums[:1]
            nr=np.int32(len(u))
            grid=(int(nr)+255)//256
        sync()
        mapped=timer()
        if not arm:
            req=np.empty((len(u)+1,4),"i4")
            req[:-1,0],req[:-1,1],req[:-1,2],req[:-1,3]=self.aligned[u],alloc[:-1],self.sizes[u],0
            req[-1]=alloc[-1]
            ranges=cp.asarray(req)
            size=ranges[-1]
        self.make_sq((grid,),(256,),(self.pages,size,ranges,nr,self.sq,epoch))
        if arm>=2:
            self.mask.fill(0)
            self.mask_rows((len(h),),(256,),(gm,pos,self.slot,self.mask))
        self.ring_doorbell((1,),(1,),(size,nr,self.bell,epoch))
        sync()
        sent=timer()
        self.transfer(n,epoch,arm>=2)
        arrived=timer()
        self.ack.fill(0)
        self.complete_sq((grid,),(256,),(self.sq,self.bell,self.cq))
        self.consume_cq((grid,),(256,),(self.cq,self.bell,self.ack,epoch))
        ack=self.ack.get()
        complete=timer()
        ge,gq,gk=cp.asarray(ends),cp.asarray(per_query),cp.asarray(top)
        t=int(ends[-1])
        best=cp.empty((len(h),10),"u8")
        partial=cp.empty((t,10),"u8")
        common=(s.q,gm,ge,np.int32(len(h)),partial)
        if arm:
            self.indirect_top((t,),(256,),(self.landed,*common,pos,inv,self.slot))
        else:
            self.aligned_top((t,),(256,),(self.landed,*common,self.ids))
        s.list_top((len(h),),(128,),(partial,ge,best))
        s.batch_top((4,),(128,),(best,gq,gk,s.result))
        answer=s.result.get()
        end=timer()
        assert int(ack[0])==n
        ev=self.events
        elapsed=[cp.cuda.get_elapsed_time(a,b) for a,b in zip(ev,ev[1:])]
        free,total=cp.cuda.runtime.memGetInfo()
        assert total-free<=LIMIT
        return (answer,[(mapped-begin)/1e6,(sent-mapped)/1e6,(complete-arrived)/1e6,
                         (end-complete)/1e6,*elapsed,total-free])

    def audit(self,arm,plan,unique):
        n=len(unique)
        num=n if arm else len(plan[1])
        assert np.array_equal(self.bell.get(),[self.epoch,num,n,0])
        cmd=self.sq[:num].get()
        assert np.all(cmd[:,3]==self.epoch)
        if arm:
            assert np.array_equal(self.slot[cp.asarray(unique)].get(),np.arange(n))
            assert np.array_equal(cmd[:,0],unique)
            assert np.array_equal(cmd[:,1],np.arange(n)) and (cmd[:,2]==1).all()
        else:
            assert np.array_equal(cmd[:,0],self.aligned[plan[1]])
            assert np.array_equal(cmd[:,2],self.sizes[plan[1]])
            assert np.array_equal(cmd[:,1],np.cumsum(np.r_[0,cmd[:-1,2]]))
        if arm>=2:
            pp=self.maps[arm][0]
            selected=np.concatenate([pp[self.off[k]:self.off[k+1]] for k in plan[1]])
            expected_mask=np.zeros(n,"u4")
            np.bitwise_or.at(expected_mask,np.searchsorted(unique,selected//4),1<<(selected%4))
            masks=self.mask[:n].get()
            assert np.array_equal(masks,expected_mask) and (masks>0).all() and (masks<=15).all()
        else:
            masks=np.full(n,15,"u4")
        return (sha256(unique.view("u1")).hexdigest(),sha256(cmd.view("u1")).hexdigest(),
                sha256(masks.view("u1")).hexdigest()),np.bitwise_count(masks)


def run(out,smoke):
    print(json.dumps(dict(cupy=cp.__version__,cuda=cp.cuda.runtime.runtimeGetVersion(),
                          numpy=np.__version__,cuvs=cuvs.__version__,smoke=smoke)),flush=True)
    b=Bench()
    rng=np.random.default_rng(CFG["seed"])
    n=4 if smoke else CFG["queries"]//4
    orders=[rng.permutation(len(ARMS)) for _ in range(n)]
    groups=np.array_split(rng.permutation(n),(n+CFG["block"]-1)//CFG["block"])
    def lists(batch):
        idx=np.r_[batch,batch+256]
        return np.unique(ranks[idx][active[idx]])
    result,ans,digests,media=[],[],[],[]
    cache={}
    with TemporaryDirectory() as tmp:
        sim=create_engine(tmp)
        for g,batch in enumerate(groups):
            if g+1<len(groups):
                off=b.s.offsets
                for h in lists(groups[g+1]):
                    os.posix_fadvise(b.s.fd,int(off[h])*4096,int(off[h+1]-off[h])*4096,os.POSIX_FADV_WILLNEED)
            keys,dest=b.s.fill([dict(unique=lists(batch))])
            # Store address arrays until the end of each group, then replay
            # off-clock to avoid competing with CPU submission work.
            replay=[]
            for rep in range(CFG["repeats"]):
                order=rng.permutation(batch)
                warm=CFG["warmups"]
                for step,i in enumerate([*order[-warm:],*order]):
                    idx=rep*256+i
                    plan=b.routed(idx,keys,dest)
                    distinct=np.unique(np.concatenate([b.maps[1][0][b.off[k]:b.off[k+1]] for k in plan[1]])).size
                    for rank,arm in enumerate(orders[i][::(-1 if rep else 1)]):
                        pages=b.prep(arm,plan)
                        answer,times=b.timed(arm,plan,len(pages))
                        hashes,sizes=b.audit(arm,plan,pages)
                        assert np.array_equal(answer,expected[idx]),(idx,arm,answer,expected[idx])
                        if not arm:
                            assert len(pages)==aligned_ref["pages"][idx]
                        elif arm==1:
                            assert len(pages)==page_counts[idx,3]
                        if step<warm:
                            continue
                        hit=(answer[:,:,None]==truth[i*4:i*4+4,None,:]).any(1).sum()
                        assert hit==rows[idx,2]
                        count=len(pages) if arm else len(plan[1])
                        chunks=int(sizes.sum())
                        if arm==2:
                            assert chunks==distinct
                        tick=round(np.median(times[4:7])*3e9/chunks)
                        replay.append((idx,arm,pages,tick,hashes[0]+hashes[2],sizes))
                        result.append((idx,rep,i*4,arm,rank,b.epoch,hit,rows[idx,3],len(pages),count,distinct,tick,chunks,*times))
                        ans.append(answer)
                        digests.append(hashes)
            for idx,arm,pages,tick,digest,sizes in replay:
                t=np.empty((2,len(CFG["depths"])))
                for k,depth in enumerate(CFG["depths"]):
                    if (digest,depth) not in cache:
                        cache[digest,depth]=sim(pages.ctypes.data,len(pages),depth,0,sizes.ctypes.data)/3e9
                    t[0,k]=cache[digest,depth]
                    t[1,k]=sim(pages.ctypes.data,len(pages),depth,tick,sizes.ctypes.data)/3e9
                assert np.all(t[1]>=t[0]-1e-10)
                if arm<2:
                    ref=aligned_ref["wait_ms"][idx] if not arm else waits[idx,3]
                    np.testing.assert_allclose(t[0],ref,atol=1e-10,rtol=0)
                media.append(t)
            if g%2==0:
                print("group",g,"of",len(groups),"peak",max(x[-1] for x in result),flush=True)
    assert len(result)==n*2*len(ARMS)
    np.savez_compressed(out/"batches.npz",data=result,ids=ans,hashes=digests,media_ms=media,
        depths=CFG["depths"],arms=ARMS,capacity_pages=[b.aligned[-1]]+[len(e[2])//4 for e in b.maps[1:]],
        columns=["trace_index","repeat","query_offset","arm","order","epoch","hits","route_ms",
                 "pages","commands","distinct_ids","sink_ticks","chunks","map_ms","sq_ms","cq_ms","score_ms",
                 "write0_ms","write1_ms","write2_ms","copy_ms","peak_bytes"])
    print("checked",len(result),"observations, ordered IDs, SQ ranges, page and CQ counts match",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    raw=np.load(BASE/"staged/p35.npz")
    rows=raw["data"]
    ranks=raw["selected_heads"].reshape(512,4,35)
    active=raw["active"].reshape(ranks.shape)
    expected=raw["answers"].reshape(512,4,10)
    query=np.load("build/laion-ivf/graph-v1/query.npy")[:1024]
    truth=np.load("build/laion-ivf/scale/data/30m.gt.npy")[256:1280]
    layout=np.load(LAYOUT/"layout.npz")
    aligned_ref=np.load(ALIGNED/"results/paired-001/raw/aligned.npz")
    assert list(layout["depths"])==CFG["depths"]==list(aligned_ref["depths"])
    page_counts,waits=layout["pages"],layout["wait_ms"]
    run(args.out,args.smoke)

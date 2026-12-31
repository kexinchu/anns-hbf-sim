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
from spann30_staged import gap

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
    return pos,cp.asarray(pos),cp.asarray(inverse)


class Bench:
    def __init__(self):
        self.service=Search(BASE,resident_fixture=True)
        self.offset=np.load(BASE/"directory.npz")["record_offsets"].astype("i4")
        self.host_pos,self.pos,self.inverse=physical_index(self.offset)
        self.ids=cp.asarray(np.fromfile(BASE/"posting_ids.i32","<i4"))
        self.aligned=cp.empty(int(page_counts[:,0].max())*4096,"u1")
        src=(FRONTIER/"spann30_query.cu").read_text()+"\n"+(HERE.parents[1]/"E008_gpu-single-copy/code/layout.cu").read_text()+"\n"+(HERE/"align.cu").read_text()
        mod=cp.RawModule(code=src,options=("-std=c++17",))
        for name in ("aligned_top","stage_aligned","mark_pages","count_words","scan_blocks","emit_pages","stage_payload","indirect_top"):
            setattr(self,name,mod.get_function(name))
        self.bits=cp.empty(234375,"u4")
        self.local=cp.empty(234375,"i4")
        self.sums=cp.empty(1025,"i4")
        self.slot=cp.empty(N//4,"i4")
        self.pages=cp.empty(N//4,"i4")
        self.written=cp.empty(N,"i4")
        self.packed=cp.empty(int(page_counts[:,3].max())*4096,"u1")
        self.dist=cp.empty((4,35),"f4")

    def issue(self,meta):
        self.bits.fill(0)
        self.mark_pages((len(meta),),(256,),(meta,self.pos,self.bits))
        self.count_words((916,),(256,),(self.bits,self.local,self.sums))
        self.scan_blocks((1,),(1024,),(self.sums,))
        self.emit_pages((916,),(256,),(self.bits,self.local,self.sums,self.pages,self.slot))

    def plan(self,idx,keys,dest):
        s=self.service
        rank=ranks[idx]
        mask=active[idx]
        h=rank[mask]
        lists=np.unique(h)
        assert np.array_equal(keys[np.searchsorted(keys,h)],h)
        assert np.diff(aligned_offsets)[lists].sum()==page_counts[idx,0]
        lo=int(rows[idx,1])
        s.q.set(query[lo:lo+4])
        s.head_score((5,4),(256,),(s.hvec,s.q,cp.asarray(rank),np.int32(35),self.dist))
        top=(self.dist.get()[:,:10].copy().view("u4").astype("u8")<<32)|s.ids[rank[:,:10]]
        length=s.counts[h]
        ends=np.cumsum((length+63)//64,dtype="i4")
        group=np.cumsum(mask.sum(1),dtype="i4")
        owner=np.broadcast_to(np.arange(4,dtype="i4")[:,None],rank.shape)[mask]
        slots=dest[np.searchsorted(keys,h)]
        unique=np.unique(np.concatenate([self.host_pos[self.offset[i]:self.offset[i+1]] for i in lists])//4)
        assert len(unique)==page_counts[idx,3]
        # Only the fixture uses an untimed page map. Clear it before timing the actual issue.
        meta=np.column_stack((slots,length,owner,self.offset[h])).astype("i4")
        device_meta=cp.asarray(meta)
        self.slot[cp.asarray(unique)]=cp.arange(len(unique),dtype="i4")
        self.written.fill(0)
        self.stage_payload((len(h),),(256,),(s.device,device_meta,self.pos,self.slot,self.packed,self.written))
        selected,first,inv=np.unique(h,return_index=True,return_inverse=True)
        sizes=aligned_offsets[selected+1]-aligned_offsets[selected]
        targets=np.cumsum(np.r_[0,sizes],dtype="i4")[:-1]
        self.aligned_slot=targets[inv]
        self.stage_aligned((len(selected),),(256,),(s.device,cp.asarray(meta[first]),cp.asarray(targets),self.aligned))
        self.slot.fill(-1)
        self.sums.fill(-1)
        self.pages.fill(-1)
        sync()
        return slots,length,owner,h,ends,group,top,unique

    def timed(self,idx,plan,single):
        s=self.service
        slots,length,owner,h,ends,group,top,unique=plan
        # Same eviction before either arm. No staging or IDs leak through the page map.
        self.written.fill(0)
        sync()
        if not single:
            gap(waits[idx,0,-1])
        start=perf_counter_ns()
        meta=np.empty((len(h),4),"i4")
        meta[:,0],meta[:,1],meta[:,2]=slots if single else self.aligned_slot,length,owner
        meta[:,3]=self.offset[h]
        gm=cp.asarray(meta)
        if single:
            self.issue(gm)
            sync()
            finish=perf_counter_ns()
            gap(waits[idx,3,-1])
            restart=perf_counter_ns()
        else:
            finish=restart=start
        ge,gq,gk=cp.asarray(ends),cp.asarray(group),cp.asarray(top)
        t=int(ends[-1])
        best=cp.empty((len(h),10),"u8")
        partial=cp.empty((t,10),"u8")
        common=(s.q,gm,ge,np.int32(len(h)),partial)
        if single:
            self.indirect_top((t,),(256,),(self.packed,*common,self.pos,self.inverse,self.slot))
        else:
            self.aligned_top((t,),(256,),(self.aligned,*common,self.ids))
        s.list_top((len(h),),(128,),(partial,ge,best))
        s.batch_top((4,),(128,),(best,gq,gk,s.result))
        answer=s.result.get()
        end=perf_counter_ns()
        free,total=cp.cuda.runtime.memGetInfo()
        assert total-free<=LIMIT
        assert np.array_equal(answer,expected[idx]),(idx,single,answer,expected[idx])
        return answer,(finish-start)/1e6,(end-restart)/1e6,total-free

    def check(self,unique):
        count=int(self.sums[916].get())
        assert count==len(unique)
        p=self.pages[:count].get()
        assert np.array_equal(p,unique)
        assert np.array_equal(self.slot[cp.asarray(p)].get(),np.arange(count))
        return sha256(p.astype("<i4",copy=False).tobytes()).hexdigest()


def run(out,smoke):
    print(json.dumps(dict(cupy=cp.__version__,cuda=cp.cuda.runtime.runtimeGetVersion(),numpy=np.__version__,
                          cuvs=cuvs.__version__,smoke=smoke)),flush=True)
    b=Bench()
    rng=np.random.default_rng(CFG["seed"])
    n=8 if smoke else len(query)//4
    first=rng.integers(0,2,n)
    groups=np.array_split(rng.permutation(n),(n+CFG["block"]-1)//CFG["block"])
    def group_lists(batch):
        idx=np.r_[batch,batch+256]
        return np.unique(ranks[idx][active[idx]])
    def advise(batch):
        off=b.service.offsets
        for h in group_lists(batch):
            os.posix_fadvise(b.service.fd,int(off[h])*4096,int(off[h+1]-off[h])*4096,os.POSIX_FADV_WILLNEED)
    result,ans,digests=[],[],[]
    for g,batch in enumerate(groups):
        if g+1<len(groups):
            advise(groups[g+1])
        keys,dest=b.service.fill([dict(unique=group_lists(batch))])
        for rep in range(CFG["repeats"]):
            order=rng.permutation(batch)
            warm=CFG["warmups"]
            for step,i in enumerate([*order[-warm:],*order]):
                idx=rep*256+i
                plan=b.plan(idx,keys,dest)
                arm=int(first[i])^rep
                pair=[None,None]
                for j in (arm,1-arm):
                    pair[j]=b.timed(idx,plan,j)
                page_hash=b.check(plan[-1])
                if step<warm:
                    continue
                old,new=pair
                hit=(old[0][:,:,None]==truth[i*4:i*4+4,None,:]).any(1).sum()
                assert hit==rows[idx,2]
                result.append((idx,rep,i*4,arm,hit,rows[idx,3],old[2],new[1],new[2],
                               page_counts[idx,0],page_counts[idx,3],waits[idx,0,-1],waits[idx,3,-1],
                               max(old[-1],new[-1])))
                ans.append([old[0],new[0]])
                digests.append(page_hash)
        if g%4==0:
            print("group",g,"of",len(groups),"peak",max(x[-1] for x in result),flush=True)
    assert len(result)==n*2
    np.savez_compressed(out/"batches.npz",data=result,ids=ans,page_sha256=digests,columns=[
        "trace_index","repeat","query_offset","single_first","hits","route_ms","old_ms","issue_ms",
        "indirect_ms","old_pages","tuple_pages","old_wait_ms","tuple_wait_ms","peak_bytes"])
    print("checked",len(result),"paired observations, all pages, inverse slots, IDs and hits matched",flush=True)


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
    assert list(layout["names"])==["replica","id","owner","tuple"]
    assert list(layout["depths"])==CFG["depths"]
    page_counts,waits=layout["pages"],layout["wait_ms"]
    sys.path.insert(0,"experiments/E001_media-crossover/code")
    from replay import engine,ranges
    counts=np.load(BASE/"directory.npz")["counts"].astype("i8")
    aligned_offsets=np.cumsum(np.r_[0,(counts+3)//4])
    with TemporaryDirectory() as tmp:
        sim=engine(Path(tmp))
        for i in range(len(rows)):
            selected=np.unique(ranks[i][active[i]])
            starts,ends=ranges(aligned_offsets[selected],aligned_offsets[selected+1])
            page_counts[i,0]=(ends-starts).sum()
            for k,depth in enumerate(CFG["depths"]):
                waits[i,0,k]=sim(starts.ctypes.data,ends.ctypes.data,len(starts),depth,3072)/(3072*3e6)
    np.savez_compressed(args.out/"aligned.npz",offsets=aligned_offsets,pages=page_counts[:,0],wait_ms=waits[:,0,:],depths=CFG["depths"])
    run(args.out,args.smoke)

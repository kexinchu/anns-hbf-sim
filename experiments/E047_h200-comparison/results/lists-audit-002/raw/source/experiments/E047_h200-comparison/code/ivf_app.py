"""Calibrate logical page formation, RaBitQ extension, reranking and stopping."""
import json,sys
from pathlib import Path
from time import perf_counter_ns as tick
import numpy as np
import cupy as cp
from spill import Spill
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'experiments/E029_ivf-device-pages/code'))
from live_fixture_aio import FixtureAIO
HOT,RAW=6500000,7500000
def sync():cp.cuda.runtime.deviceSynchronize()
def mem():
    sync()
    a,t=cp.cuda.runtime.memGetInfo()
    return t-a

def fixture(source,lib,ids):
    pg=np.unique(ids)
    aio=FixtureAIO(source,32768,lib)
    data=np.empty((len(pg),4096),'u1')
    for i in range(0,len(pg),32768):data[i:i+32768]=aio.read(pg[i:i+32768])
    print('preloaded',len(data),'pages',flush=True)
    def load(pages):
        inds=np.searchsorted(pg,pages)
        assert np.array_equal(pg[inds],pages)
        return np.ascontiguousarray(data[inds])
    return load

class Work:
    def __init__(self,b,module,capacity):
        self.b=b
        self.page=cp.empty(b*512,'i4')
        self.cuts=cp.zeros(5,'i4')
        self.slots=cp.empty(b*512,'i4')
        self.keys=cp.empty(b*512,'u8')
        self.head=cp.empty(b*512,'i4')
        self.stage=cp.empty((capacity,4096),'u1')
        self.stable=cp.zeros(b,'i4')
        self.active=cp.empty(b,'i4')
        self.initial=cp.full((b,10),-1,'i8')
        self.exact=cp.empty((b,256),'f4')
        self.plan0,self.plan1,self.plan2,self.feedback=(module.get_function(k) for k in ('make_keys','heads','bind_keys','feedback'))

    def plan(self,ids,width,phase):
        n=self.b*width
        grid=((n+127)//128,)
        block=(128,)
        keys=self.keys[:n]
        self.plan0(grid,block,(ids,np.int32(self.b),np.int32(width),np.int32(phase),self.page,self.cuts,keys,self.slots))
        keys.sort()
        self.plan1(grid,block,(keys,self.head,np.int32(n)))
        rank=cp.cumsum(self.head[:n],dtype=cp.int32)
        self.plan2(grid,block,(ids,np.int32(width),np.int32(phase),keys,rank,np.int32(n),self.cuts,self.page,self.slots))

    def check(self,ids,phase,seen):
        cold=phase<0
        a=ids.ravel()
        width=8 if cold else 4
        offset=RAW if cold else 0
        valid=a>=HOT if cold else a>=0
        p=a[valid]//width+offset
        fresh=np.setdiff1d(np.unique(p),seen,assume_unique=True)
        combined=np.concatenate((seen,fresh))
        j=max(0,phase)
        assert np.array_equal(self.cuts[j:j+2].get(),[len(seen),len(combined)])
        assert np.array_equal(self.page[:len(combined)].get(),combined)
        loc=self.slots[:a.size].get()[valid]
        assert np.array_equal(combined[loc//width],p)
        assert np.array_equal(loc%width,a[valid]%width)
        return combined

    def decode(self,ep,ids):
        b=self.b
        q=ep.gq[:b]
        u=q@ep.rot
        sc=cp.maximum(cp.max(cp.abs(u),axis=1)/cp.float32(127.),cp.float32(1e-12))
        packed=cp.rint(u/sc[:,None]).astype('i1').view('i4')
        dc=ep.norm[None,:]-2*(u@ep.cent.T)
        estimates=cp.empty((b,512),'f4')
        ep.decoder((128,b),(128,),(ids,self.slots,ep.hot,self.stage,u,packed,sc,dc,
            np.int32(len(ep.cent)),cp.sum(u,axis=1),cp.sum(q*q,axis=1),np.int32(512),np.int32(HOT),estimates))
        selected=cp.argsort(estimates,axis=1)[:,:256]
        return cp.take_along_axis(ids,selected,axis=1)

    def score(self,ep,ids,width,j,prev):
        b=self.b
        if width==32 and j==0:self.stable.fill(0)
        part=cp.empty((b,width),'f4')
        ep.l2((width,b),(32,),(self.stage,self.slots,ep.gq,part,np.int32(width)))
        hi=(j+1)*width
        self.exact[:,j*width:hi]=part
        selected=cp.argsort(self.exact[:,:hi],axis=1)[:,:10]
        top=cp.take_along_axis(ids,selected,axis=1)
        if width==32:
            self.feedback(((b+127)//128,),(128,),(top,prev,self.stable,self.active,np.int32(b)))
        if width==256 or j==2:
            # Return the actual ordered answer. The GPU feedback mask is audited outside timing.
            top.get()
        return top

def main(raw,scan,profile):
    short=np.load(scan/'short.npy')[:256]
    z=np.load('build/tier-frontier/ivf/30m.p350.w256.n1024.npz')
    final=z['candidates'][:256].astype('i8')
    ans=z['answers'][:256]
    ep=Spill(30)
    del ep.stage,ep.buf,ep.host
    ep.gq=cp.empty((256,512),'f4')
    cp.get_default_memory_pool().free_all_blocks()
    start=mem()
    print('after index',start,flush=True)
    cold=fixture(ep.ext,ep.reader,short[short>=HOT]//8)
    exact=fixture(ep.raw,ep.disk,final//4)
    code=cp.RawModule(code=Path(__file__).with_name('ivf_plan.cu').read_text())
    monitor=[]
    for b in (1,2,4,8,16,32,64,128,256):
        def trial():
            rows=[]
            capacity=max(np.unique(h[h>=HOT]//8).size for h in short.reshape(-1,b,512))
            work=Work(b,code,capacity)
            nt=3 if profile else 6
            def price(label,fn,*args):
                val=fn(*args)
                sync()
                for _ in range(nt):
                    if profile:cp.cuda.nvtx.RangePush(f'ivf.{b}.{label}.{startq}')
                    t=tick()
                    val=fn(*args)
                    sync()
                    wall_us=(tick()-t)/1000
                    if profile:cp.cuda.nvtx.RangePop()
                    rows.append(dict(b=b,start=int(startq),stage=label,wall_us=wall_us))
                return val
            mismatches=[]
            for startq in np.linspace(0,256//b-1,min(6,256//b),dtype=int)*b:
                sl=slice(startq,startq+b)
                ep.gq[:b].set(ep.q[256+startq:256+startq+b])
                ids=cp.asarray(short[sl],dtype='i8')
                frozen=cp.asarray(final[sl],dtype='i8')
                price('cold',work.plan,ids,512,-1)
                pages=work.check(short[sl],-1,np.array([],dtype='i8'))
                work.stage[:len(pages)].set(cold(pages-RAW))
                current=price('decode',work.decode,ep,ids)
                mismatches.append(int((current.get()!=final[sl]).sum()))
                for width in [256,32]:
                    seen=np.empty(0,dtype='i8')
                    prev=work.initial
                    for j in range(1 if width==256 else 3):
                        price(f'plan{width}r{j}',work.plan,frozen,width,j)
                        allpages=work.check(final[sl,j*width:(j+1)*width],j,seen)
                        fresh=allpages[len(seen):]
                        work.stage[len(seen):len(allpages)].set(exact(fresh))
                        seen=allpages
                        # The stable count is stateful. For repeated timing restore
                        # the previous counter before every invocation.
                        before=work.stable.copy()
                        def do_score():
                            if width==32 and j>0:cp.copyto(work.stable,before)
                            return work.score(ep,frozen,width,j,prev)
                        prev=price(f'score{width}r{j}',do_score)
                        hot_slots=work.slots[:b*width] & np.int32(1023)
                        hot_dist=cp.empty((b,width),dtype='f4')
                        price(f'hot{width}r{j}',ep.l2,(width,b),(32,),(work.stage,hot_slots,ep.gq,hot_dist,np.int32(width)))
                        if width==32:
                            assert np.all(work.active.get()==int(j<2)),(j,work.active.get())
                    assert np.array_equal(prev.get(),ans[sl]),('answer',b,startq,np.sum(prev.get()!=ans[sl]))
            pool=cp.get_default_memory_pool()
            return dict(b=b,rows=rows,resident=mem(),landing=int(work.stage.nbytes),pool=int(pool.total_bytes()),
                live=int(pool.used_bytes()),decode_ordered_position_delta=mismatches)
        cp.get_default_memory_pool().free_all_blocks()
        m=trial()
        monitor.append(m)
        print('batch',b,'stages',len(m['rows']),'used',m['resident'],'landing',m['landing'],'decode position delta',m['decode_ordered_position_delta'],flush=True)
    (raw/'app.json').write_text(json.dumps(dict(start=start,monitor=monitor),indent=1))
    if not profile:
        # Independent complete verification of both ordered outputs from the
        # archived candidates. Work is outside every calibration range.
        cp.get_default_memory_pool().free_all_blocks()
        b=64
        all_final=z['candidates'][:1024].astype('i8')
        extra=fixture(ep.raw,ep.disk,all_final[256:]//4)
        work=Work(b,code,b*256)
        results={}
        for width in (256,32):
            tops=[]
            for i in range(0,1024,b):
                load=extra if i>=256 else exact
                sl=slice(i,i+b)
                ep.gq[:b].set(ep.q[256+i:256+i+b])
                ids=cp.asarray(all_final[sl])
                prev=work.initial
                seen=np.empty(0,dtype='i8')
                for j in range(1 if width==256 else 3):
                    work.plan(ids,width,j)
                    pages=work.check(all_final[sl,j*width:(j+1)*width],j,seen)
                    work.stage[len(seen):len(pages)].set(load(pages[len(seen):]))
                    seen=pages
                    prev=work.score(ep,ids,width,j,prev)
                    if width==32:assert np.all(work.active.get()==int(j<2))
                tops.append(prev.get())
            answer=np.concatenate(tops)
            hits=int((answer[:,:,None]==ep.truth[256:1280,None,:10]).any(2).sum())
            print('full 1024x10 ordered verification',width,'hits',hits,'rank mismatches',int((answer!=z['answers'][:1024]).sum()),flush=True)
            results['answer'+str(width)]=answer
        np.savez(raw/'verified.npz',**results)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]),len(sys.argv)>3)

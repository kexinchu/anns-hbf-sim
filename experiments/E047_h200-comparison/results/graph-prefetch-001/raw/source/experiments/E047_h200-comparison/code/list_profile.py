"""Run a separate Nsight Systems sample. Nothing here mutates primary timings."""
from list_common import *
import list_spann as S
import list_rummy as Rm
from concurrent.futures import ThreadPoolExecutor
import gc,os
out=Path(sys.argv[1]);tags=[]
def price(method,B,stage,j,work,fn,*args):
    label=f'list.{method}.{B}.{stage}.{j}'
    cp.cuda.Stream.null.synchronize();cp.cuda.nvtx.RangePush(label)
    val=fn(*args);cp.cuda.Stream.null.synchronize();cp.cuda.nvtx.RangePop()
    tags.append([label,int(work)])
    return val
def spann():
    S.out=out;S.initialize();s=S.s
    workers=ThreadPoolExecutor(max_workers=8)
    S.host=np.frombuffer(cp.cuda.alloc_pinned_memory(256<<20),'u1')
    heads=np.unique(S.heads[:160][S.active[:160]])
    s.device=cp.empty((6<<30)+(160<<20),'u1')
    dest,n=S.fill(heads,workers);workers.shutdown()
    for B in (1,2,4,8,16,24,32,48,64,72,80,84,85,88,96,112,128,144,160):
        S.config(B)
        for i in range(3):s.route(S.q[:B],35)
        p=S.frozen(0,B)
        S.costs(p,heads,dest);s.q.set(S.q[:B]);s.score(p,heads,dest)
        for k in range(6):
            j=k%(160//B);lo=j*B;hi=lo+B
            price('spann',B,'route',k,B,s.route,S.q[lo:hi],35)
            p=S.frozen(lo,hi);w=p['counts'].sum()
            ans,_=price('spann',B,'score',k,w,s.score,p,heads,dest)
            np.testing.assert_array_equal(ans,S.answers[lo:hi])
            price('spann',B,'dist',k,w,S.costs,p,heads,dest)
        print('profiled SPANN',B,flush=True)
    s.device=S.host=None;S.s=None
def rummy():
    Rm.out=out;Rm.initialize();s=Rm.s
    frozen=Rm.get('rummy')[0];p=cp.empty((128,1280),'f4');ids=cp.empty_like(p,dtype='i4')
    s.distance=cp.empty((128,s.capacity),'f4')
    pool=ThreadPoolExecutor(max_workers=8)
    def fill(job):
        src,dst,rows=job
        assert os.preadv(s.raw_file.fileno(),[s.host[dst:dst+rows]],src*1024)==rows*1024
    for B in (1,2,4,8,16,32,64,128):
        words=(B+31)//32
        s.gq=cp.empty((B,512),'f4');s.meta=cp.empty((B*300,4),'i4');s.mask=cp.empty((B*300,words),'u4')
        for i in range(3):Rm.plan(B,0,frozen[:B],words)
        for j in range(8):
            lo=j*B;hi=lo+B
            meta,m,steps,mx,qq,ls,cuts,*_=price('rummy',B,'route',j,B,Rm.plan,B,lo,frozen[lo:hi],words)
            gi=int((len(steps)-2)*j/8)
            l,h=map(int,steps[gi:gi+2])
            gmeta=s.meta[l:h];gmask=s.mask[l:h]
            work=int(meta[ls[cuts[gi]:cuts[gi+1]],1].sum())
            jobs=[(int(row),int(dst),int((size+3)//4*4)) for row,size,mask,dst in meta[l:h]]
            list(pool.map(fill,jobs))
            buf=s.buffers[j%2];buf.set(s.host);s.sync()
            sp=(((int(mx[gi])+7)//8,h-l),(256,),(buf,s.gq,gmeta,I(s.capacity),s.distance,gmask,I(words),I(B)))
            rp=((h-l,B),(32,),(s.distance,s.labels,gmeta,I(s.capacity),I(h-l),I(0),I((h-l)*10),np.bool_(False),p,ids,gmask,I(words)))
            if not j:
                for _ in range(3):Rm.score(*sp);Rm.top(*rp);Rm.hot(*sp)
                s.sync()
            def score():
                Rm.score(*sp);Rm.top(*rp)
            price('rummy',B,'score',j,work,score)
            price('rummy',B,'hot',j,work,Rm.hot,*sp)
        print('profiled RUMMY',B,flush=True)
    pool.shutdown()
if __name__=='__main__':
    spann();gc.collect()
    cp.get_default_memory_pool().free_all_blocks();cp.get_default_pinned_memory_pool().free_all_blocks()
    rummy()
    (out/'tags.json').write_text(json.dumps(tags,indent=2))

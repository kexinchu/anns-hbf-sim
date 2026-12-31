"""T172 original SPANN. Re-execute the immutable E046 p35 list memberships
for each B. Real CAGRA, physical posting records, and GPU Top10 at each width.
"""
import os
from concurrent.futures import ThreadPoolExecutor
from list_common import *
sys.path.insert(0,str(T))
import spann30_query as mod
def initialize():
    global a,b,c,d,e,s,hot,heads,active,answers,q,hvec,keys
    s=mod.Search(POST,resident_fixture=True)
    q,_=inputs();heads,active,answers,*_=get('spann')
    raw=(T/'spann30_query.cu').read_text()
    alt=raw.replace('image+size_t(m.x)*4096','image').replace('size_t(begin+row)*1028','size_t((begin+row)&255)*1028')
    assert 'image+size_t(m.x)' not in alt
    (out/'hot.cu').write_text(alt)
    hot=cp.RawModule(code=alt,options=('-std=c++17',)).get_function('tile_top')
    a,b,c,d,e=events(5)
    # Rescore the fixed selected head rows. Only head IDs and full active lists
    # from the frozen service pass determine the retrieval target at every B.
    hvec=cp.empty((len(q),35),'f4')
    s.head_score((5,N),(256,),(s.hvec,cp.asarray(q),cp.asarray(heads),I(35),hvec))
    d0=hvec.get();cap=d0[:,:1]*1.8
    assert np.array_equal(active,((d0<=cap)|(cap<=.1))&(s.counts[heads]>0))
    keys=(d0[:,:10].copy().view('u4').astype('u8')<<32)|s.ids[heads[:,:10]]
def config(n):
    mod.B=n;s.q=cp.empty((n,512),'f4');s.result=cp.empty((n,10),'i4')
    s.configs={}
    s.configure(35)
def route(x):
    n=len(x);params,neighbors,dist=s.configure(35)
    s.q.set(x);a.record()
    mod.cagra.search(params,s.index,s.q,35,neighbors=neighbors,distances=dist,resources=s.resources)
    b.record();s.head_score((5,n),(256,),(s.hvec,s.q,neighbors,I(35),dist));c.record()
    order=cp.argsort(dist,axis=1)
    take=cp.take_along_axis(neighbors,order,axis=1)
    ds=cp.take_along_axis(dist,order,axis=1);d.record();d.synchronize()
    device=np.array([duration(a,b),duration(b,c),duration(c,d)])
    r=s.route(x,35)
    return r,device
def frozen(lo,hi):
    selected=heads[lo:hi][active[lo:hi]]
    sizes=s.counts[selected]
    h,inv=np.unique(selected,return_inverse=True)
    return dict(counts=sizes,unique=h,inverse=inv,owner=np.where(active[lo:hi])[0].astype('i4'),
        ends=np.cumsum((sizes+63)//64,dtype='i4'),per_query=np.cumsum(active[lo:hi].sum(1),dtype='i4'),
        headkeys=keys[lo:hi])
def prepare():
    res={}
    for B in SBS:
        z=source('spann',B)
        slots=int(np.max(np.diff(z['cuts'])))*4096
        if slots>7<<30:
            print('invalid staging alone',B,slots,flush=True)
            # Expose a capacity-only point without fabricated time or GPU replay.
            t=budget(z,*[np.zeros(len(z['batch']))]*6,0,slots,capacity_only=True)
            with (out/f'traces/spann_b{B}.npz').open('xb') as f:np.savez(f,**t)
            continue
        nb=len(z['batch'])
        v=dict(route=np.zeros((nb,4)),scores=np.zeros((nb,5)),flow=np.zeros((nb,2),'i8'),
               directions=np.zeros(nb,'i4'),answers=np.empty_like(answers))
        for j,(lo,hi) in enumerate(batches('spann',B)):
            if j==0 or hi-lo<B:
                config(hi-lo)
                for _ in range(3):route(q[lo:hi])
            r,dev=route(q[lo:hi])
            v['route'][j]=[r['route_ms']*1e3,*dev]
            v['directions'][j]=np.any(r['rank']!=heads[lo:hi],axis=1).sum()
        cp.cuda.Stream.null.synchronize();cp.get_default_memory_pool().free_all_blocks()
        shared=peak()+s.offsets.nbytes+s.ids.nbytes+s.counts.nbytes
        res[B]=(z,v,shared,slots)
        print('route B',B,'elapsed',round((ns()-begin)/1e9,2),'GPU MiB',round(shared/2**20,1),
            'rank changes',int(v['directions'].sum()),flush=True)
    return res
def costs(plan,unique,dest):
    n=len(plan['per_query']);slots=dest[np.searchsorted(unique,plan['unique'])]
    counts=plan['counts'];lg=len(counts);ntiles=int(plan['ends'][-1])
    gmeta=cp.asarray(np.column_stack((slots[plan['inverse']],counts,plan['owner'],np.zeros(lg,'i4'))).astype('i4'))
    ends=cp.asarray(plan['ends']);per=cp.asarray(plan['per_query']);hk=cp.asarray(plan['headkeys'])
    part=cp.empty((ntiles,10),'u8');g=cp.empty((lg,10),'u8')
    score=((ntiles,),(256,),(s.device,s.q,gmeta,ends,I(lg),part))
    red=((lg,),(128,),(part,ends,g));last=((n,),(128,),(g,per,hk,s.result))
    cp.cuda.Stream.null.synchronize()
    a.record();s.tile_top(*score);b.record();s.list_top(*red);c.record()
    s.batch_top(*last);d.record();hot(*score);e.record();e.synchronize()
    return [duration(a,b),duration(b,c),duration(c,d),duration(d,e)]
def read_one(job):
    src,dest,n=job
    assert os.preadv(s.fd,[host[dest:dest+n]],src)==n
def fill(h,workers):
    size=s.offsets[h+1]-s.offsets[h]
    start=np.r_[0,np.cumsum(size,dtype='i8')]*4096
    assert start[-1]<=s.device.size
    lo=0
    while lo<len(h):
        hi=int(np.searchsorted(start,start[lo]+len(host),side='right')-1)
        assert hi>lo
        jobs=[(int(s.offsets[k])*4096,int(off-start[lo]),int(n)*4096) for k,off,n in zip(h[lo:hi],start[lo:hi],size[lo:hi])]
        list(workers.map(read_one,jobs))
        s.device[int(start[lo]):int(start[hi])].set(host[:int(start[hi]-start[lo])])
        cp.cuda.Stream.null.synchronize();lo=hi
    return (start[:-1]//4096).astype('i4'),int(start[-1])
def score(res):
    global host
    limit=max(slot for _,_,_,slot in res.values())
    s.device=cp.empty(limit,'u1')
    host=np.frombuffer(cp.cuda.alloc_pinned_memory(256<<20),'u1')
    work=ThreadPoolExecutor(max_workers=8);loaded=0
    rng=np.random.default_rng(172047)
    for step,widths in ((128,[1,2,4,8,16,32,64,128]),(96,[24,48,96])):
        for p0,p1 in batches('spann',step):
            unique=np.unique(heads[p0:p1][active[p0:p1]])
            dest,size=fill(unique,work)
            loaded+=size
            for B in map(int,rng.permutation(widths)):
                z,v,_,_=res[B];n0=None
                for lo in range(p0,p1,B):
                    hi=min(lo+B,p1);n=hi-lo;j=lo//B
                    if n!=n0:config(n);n0=n
                    plan=frozen(lo,hi)
                    assert plan['counts'].sum()==z['scored_n'][j]
                    assert len(plan['unique'])==z['unique_lists'][j]
                    s.q.set(q[lo:hi])
                    if j==0:
                        costs(plan,unique,dest)
                        s.score(plan,unique,dest)
                    device=costs(plan,unique,dest)
                    ids,ms=s.score(plan,unique,dest)
                    np.testing.assert_array_equal(ids,answers[lo:hi])
                    v['answers'][lo:hi]=ids
                    v['scores'][j]=[ms*1000,*device]
                    v['flow'][j]=[len(plan['counts']),int(plan['ends'][-1])]
            print('step',step,'to',p1,'loaded GiB',round(loaded/2**30,2),'GPU peak GiB',round(s.peak/2**30,3),'elapsed',round((ns()-begin)/1e9,2),flush=True)
            cp.get_default_memory_pool().free_all_blocks()
    work.shutdown()
def finish(res):
    for B,(z,v,shared,slots) in res.items():
        np.testing.assert_array_equal(v['answers'],answers)
        nb=len(z['batch']);n=z['batch_size']
        w,g,h,sort=v['route'].T
        t=g+h+sort;host=np.maximum(0,w-t);k=np.minimum(1,w/np.maximum(t,1e-12))
        pre=host+scale(k*g,n)+scale(k*h,5*n)+scale(k*sort,n)
        ws,cold,lg,merge,hot_us=v['scores'].T
        total=cold+lg+merge
        f=np.minimum(1,ws/np.maximum(total,1e-12));sh=np.maximum(0,ws-total)
        nl,nt=v['flow'].T
        assert np.all(nl>0)&np.all(nt>0)
        stream=distance(cold*f,hot_us*f,z['scored_n'])
        scan=sh+stream+scale(lg*f,nl)+scale(merge*f,n)
        # Per-batch query/result, head ids, slots, list descriptors and partial Top10.
        priv=slots+B*(512*4+35*24+10*12+4)+int(np.max(nl*100+nt*80))
        zeros=np.zeros(nb)
        t=budget(z,pre,host,scan,sh,zeros,zeros,shared,priv,peak_fixture=s.peak,**v)
        with (out/f'traces/spann_b{B}.npz').open('xb') as f:np.savez(f,**t)
if __name__=='__main__':
    begin=ns();out=Path(sys.argv[1]);(out/'traces').mkdir()
    initialize();res=prepare();score(res);finish(res)

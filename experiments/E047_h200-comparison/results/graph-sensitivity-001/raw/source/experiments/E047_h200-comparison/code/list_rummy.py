"""T172. Time the original RUMMY-style list scan at variable batch widths.
A CPU-only permutation of *fixture* work shares off-clock data loading. Every
actual request still goes through the original groups, masks and double buffers.
"""
from list_common import *
sys.path.insert(0,str(T))
import rummy_frontier as mod
def initialize():
    global s,a,b,c,d,score,hot,top
    s=mod.Benchmark(30,300);a,b,c,d=events(4)
    src=(T/'rummy_scan.cu').read_text()
    src=src.replace('int stride, float *distance)', 'int stride, float *distance, const unsigned *mask, int words, int nq)').replace('q<4;', 'q<nq;')
    src=src.replace('list.z & (1 << q)', 'mask[blockIdx.y*words+(q>>5)] & (1u<<(q&31))')
    src=src.replace('int *out_id)', 'int *out_id, const unsigned *mask, int words)').replace('if (info.z & (1<<q))','if (final || (mask[list*words+(q>>5)] & (1u<<(q&31))))')
    assert 'list.z &' not in src and 'info.z &' not in src
    (out/'rummy.cu').write_text(src)
    actual=cp.RawModule(code=src,options=('-std=c++11',))
    score=actual.get_function('score');top=actual.get_function('top10')
    hot=cp.RawModule(code=src.replace('data[loc*512+col]','data[(loc&255)*512+col]'),options=('-std=c++11',)).get_function('score')
def plan(B,q0,h,words):
    t0=wall0();s.gq.set(s.queries[q0:q0+B]);a.record()
    dc=s.norm[None,:]-2*((s.gq@s.rot)@s.cent.T)
    selected=cp.argpartition(dc,299,axis=1)[:,:300];b.record()
    pred=selected.get()
    u,back=np.unique(h.ravel(),return_inverse=True)
    q=np.repeat(np.arange(B,dtype='i4'),300);m=np.zeros((len(u),words),'u4')
    np.bitwise_or.at(m,(back,q>>5),np.uint32(1)<<(q&31))
    sz=s.sizes[u];counts=s.pages[u];start=s.starts[u]
    steps=group_cuts(counts);offsets=np.r_[0,counts.cumsum()]
    dest=offsets[:-1]-np.repeat(offsets[steps[:-1]],np.diff(steps))
    meta=np.column_stack((4*start,sz,np.zeros(len(u),'i4'),4*dest)).astype('i4')
    mx=np.maximum.reduceat(sz,steps[:-1])
    s.meta[:len(u)].set(meta);s.mask[:len(u)].set(m);s.sync()
    elapsed=wall(t0);device=duration(a,b)
    diff=int((np.sort(pred,axis=1)!=np.sort(h,axis=1)).any(1).sum())
    # Compact, off-clock reorder buffer mimics the native array of Top10 per list.
    ix=np.argsort(back);ls=back[ix].astype('i4');qq=q[ix];cuts=np.searchsorted(ls,steps)
    return meta,m,steps,mx,qq,ls,cuts,elapsed,device,diff
def prepare():
    tasks=[];items={};res={};frozen,_,_,_,_,_,_=get('rummy')
    for B in RBS:
        z=source('rummy',B);words=(B+31)//32
        n=max(z['unique_lists']);s.gq=cp.empty((B,512),'f4')
        s.meta=cp.empty((n,4),'i4');s.mask=cp.empty((n,words),'u4')
        for _ in range(2):plan(B,0,frozen[:B],words)
        ngrp=len(z['batch']);tmp=dict(plan=[],nlist=np.zeros(ngrp,'i4'),elapsed=np.zeros((ngrp,4)),final=[],directions=[])
        res[B]=(z,tmp);idx=0;disagree=0
        for j,(lo,hi) in enumerate(batches('rummy',B)):
            meta,m,steps,mx,qq,ls,cuts,w,t,diff=plan(B,lo,frozen[lo:hi],words)
            disagree+=diff;tmp['plan'].append([w,t]);tmp['directions'].append(diff)
            assert len(meta)==z['unique_lists'][j]
            items[B,j]=(meta,m,qq,ls,np.empty((len(qq),10),'f4'),np.empty((len(qq),10),'i4'))
            for k,(l,h) in enumerate(zip(steps,steps[1:])):
                row=int(meta[l,0]);end=int(meta[h-1,0]+(meta[h-1,1]+3)//4*4)
                assert z['batch'][idx]==j and z['list_cuts'][idx+1]-z['list_cuts'][idx]==h-l
                tmp['nlist'][idx]=h-l
                tasks.append((row,end,B,j,idx,k,int(l),int(h),int(mx[k]),int(cuts[k]),int(cuts[k+1])))
                idx+=1
        assert idx==ngrp
        print('planned',B,'frozen route query discrepancies',disagree,'elapsed',round((ns()-begin)/1e9,1),flush=True)
        cp.get_default_memory_pool().free_all_blocks()
    return sorted(tasks),items,res
def scans(tasks,items,res):
    maxw=RBS[-1];s.gq=cp.empty((maxw,512),'f4')
    s.distance=cp.empty((maxw,s.capacity),'f4');s.meta=cp.empty((128,4),'i4')
    s.mask=cp.empty(128*((maxw+31)//32),'u4');parts=cp.empty((maxw,1280),'f4');ids=cp.empty_like(parts,dtype='i4')
    cap=5*1024**2
    cp.get_default_memory_pool().free_all_blocks()
    tile=cp.empty((cap,512),'f2')
    hm=cp.cuda.alloc_pinned_memory(64<<20);host=np.frombuffer(hm,'f2').reshape(-1,512)
    base=end=-1;loads=0
    assert max(e-a for a,e,*_ in tasks)<=cap
    for ix,(row,last,B,j,idx,g,l,h,m,x,y) in enumerate(tasks):
        if row<base or last>end:
            base=row;end=min(base+cap,len(s.raw))
            assert last<=end
            for k in range(base,end,len(host)):
                nn=min(end-k,len(host));host[:nn]=s.raw[k:k+nn]
                tile[k-base:k-base+nn].set(host[:nn]);s.sync()
            loads+=end-base
            print('fixture',ix,'of',len(tasks),'GiB',round(loads/2**20,2),'peak',round(peak()/2**30,3),'elapsed',round((ns()-begin)/1e9,2),flush=True)
            assert peak()<=7*2**30
        meta,mask,qs,ls,pd,pi=items[B,j]
        s.meta[:h-l].set(meta[l:h]);s.mask[:mask[l:h].size].set(mask[l:h].ravel())
        s.gq[:B].set(s.queries[j*B:j*B+B]);buf=s.buffers[g%2]
        for src,count,_,dest in meta[l:h]:
            size=(int(count)+3)//4*4
            cp.cuda.runtime.memcpyAsync(buf.data.ptr+int(dest)*1024,tile.data.ptr+(int(src)-base)*1024,
                size*1024,cp.cuda.runtime.memcpyDeviceToDevice,0)
        s.sync()
        words=I(mask.shape[1]);stride=I((h-l)*10)
        p=(((m+7)//8,h-l),(256,),(buf,s.gq,s.meta,I(s.capacity),s.distance,s.mask,words,I(B)))
        r=((h-l,B),(32,),(s.distance,s.labels,s.meta,I(s.capacity),I(h-l),I(0),stride,np.bool_(False),parts,ids,s.mask,words))
        if ix==0:
            for _ in range(3):score(*p);top(*r);hot(*p)
            s.sync()
        a.record();score(*p);b.record();top(*r);c.record();hot(*p);d.record();s.sync()
        t0=wall0();score(*p);top(*r);s.sync();w=wall(t0)
        res[B][1]['elapsed'][idx]=[w,duration(a,b),duration(b,c),duration(c,d)]
        # Copy only the touched group span off-clock for reassembly by batch.
        rr=qs[x:y]*(h-l)+ls[x:y]-l
        pd[x:y]=parts.ravel()[:B*stride].reshape(-1,10).get()[rr]
        pi[x:y]=ids.ravel()[:B*stride].reshape(-1,10).get()[rr]
def finish(items,res):
    cp.get_default_memory_pool().free_all_blocks()
    _,_,ans,_,_,_,_=get('rummy')
    index=sum(getattr(s,k).nbytes for k in ['labels','cent','norm','rot','pages','starts','sizes'])
    for B in RBS:
        z,tmp=res[B];words=(B+31)//32;n=int(max(z['unique_lists']))
        pd=cp.empty((B*n,10),'f4');pi=cp.empty_like(pd,dtype='i4')
        dd=cp.empty((B,10),'f4');ii=cp.empty((B,10),'i4');full=[]
        for j,(lo,hi) in enumerate(batches('rummy',B)):
            meta,mask,qs,ls,x,y=items[B,j]
            idx=cp.asarray(qs*n+ls);pd.fill(cp.inf);pi.fill(2147483647)
            pd[idx]=cp.asarray(x);pi[idx]=cp.asarray(y);s.sync()
            r=((1,B),(32,),(pd,pi,s.meta,I(n*10),I(len(meta)),I(0),I(10),np.bool_(True),dd,ii,s.mask,I(words)))
            if j==0:top(*r);s.sync()
            a.record();top(*r);b.record();s.sync()
            t0=wall0();top(*r);answer=ii.get();w=wall(t0)
            tmp['final'].append([w,duration(a,b)]);full.append(answer)
        full=np.concatenate(full)
        print('actual verification B',B,'exact answer discrepancy',np.count_nonzero(full!=ans),flush=True)
        np.testing.assert_array_equal(full,ans)
        pre=np.asarray(tmp['plan']);post=np.asarray(tmp['final'])
        w,cold,other,hot=tmp['elapsed'].T
        factor=np.minimum(1,w/np.maximum(cold+other,1e-12));resid=np.maximum(0,w-cold-other)
        stream=distance(cold*factor,hot*factor,z['scored_n'])
        scan=resid+scale(other*factor,B*tmp['nlist'])+stream
        ph=np.maximum(0,pre[:,0]-pre[:,1]);mh=np.maximum(0,post[:,0]-post[:,1])
        first=ph+scale(pre[:,1],max(132,B));merge=mh+scale(np.minimum(post[:,1],post[:,0]),B)
        # Metadata/partial results and two staging groups are private per batch.
        # GPU route distance and segmented sort scratch can be reused by all W.
        shared=index+B*len(s.norm)*(4+8+8)+64*2**20
        private=2*8192*4096+B*32768*4+n*(16+words*4)+n*B*80+B*(512*4+80)
        complete=budget(z,first,ph,scan,resid,merge,mh,shared,private,answers=full,**tmp)
        with (out/f'traces/rummy_b{B}.npz').open('xb') as f:np.savez(f,**complete)
        del pd,pi;cp.get_default_memory_pool().free_all_blocks()
if __name__=='__main__':
    begin=ns();out=Path(sys.argv[1]);(out/'traces').mkdir()
    initialize();tasks,items,res=prepare()
    scans(tasks,items,res);finish(items,res)

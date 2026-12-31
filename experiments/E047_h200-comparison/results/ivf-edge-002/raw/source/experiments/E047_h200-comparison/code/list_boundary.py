"""T172. Supplementary widths near original SPANN's 7 GiB launch limits."""
from list_common import *
import csv,bisect
import list_layout as L
import list_common as C
import list_spann as S
from concurrent.futures import ThreadPoolExecutor
widths=[72,80,84,85,88,112,144,160]
def limits(out):
    heads,active,ans,o,npg,size,_=get('spann')
    base=E/'results/lists-spann-001/raw/traces'
    resident=max(int(np.load(p)['shared_bytes']) for p in base.glob('spann_b*.npz'))
    with (out/'capacity.csv').open('x') as f:
        w=csv.writer(f);w.writerow(['B','nbatch','shared','private','SQ_CQ','max_W','peak_at_W1','peak_at_W2'])
        for B in range(1,257):
            metrics=[]
            for lo,hi in batches('spann',B):
                h=heads[lo:hi][active[lo:hi]]
                n=npg[np.unique(h)].sum()
                scratch=(100+80*((size[h]+63)//64)).sum()
                metrics.append([n,scratch])
            pages,scratch=np.max(metrics,axis=0)
            private=pages*4096+scratch+B*(512*4+35*24+10*12+4)
            total=private+32*pages
            w.writerow([B,len(metrics),resident,private,32*pages,min(len(metrics),((7<<30)-resident)//total),resident+total,resident+2*total])
def allocate(cache,requested,pages,cap):
    # Reuse only offline staging across multiple independent configurations.
    occupied=sorted(cache.values());holes=[];cursor=0
    for start,n in occupied+[(cap,0)]:
        assert start>=cursor
        if start>cursor:holes.append((start-cursor,cursor))
        cursor=start+n
    holes.sort();jobs={}
    for h in sorted(requested,key=lambda k:-int(pages[k])):
        if h in cache:continue
        n=int(pages[h]);i=bisect.bisect_left(holes,(n,-1))
        if i>=len(holes):return None
        fit,x=holes.pop(i);jobs[h]=(x,n)
        if fit>n:bisect.insort(holes,(fit-n,x+n))
    return jobs
def score(res,paired=None,io_init=None):
    s=S.s;cap=(6<<18)+(160<<8);s.device=cp.empty(cap*4096,'u1')
    S.host=np.frombuffer(cp.cuda.alloc_pinned_memory(256<<20),'u1')
    work=ThreadPoolExecutor(max_workers=8,initializer=io_init)
    pages=np.diff(s.offsets)
    items=sorted((hi,lo,B,j) for B in widths for j,(lo,hi) in enumerate(batches('spann',B)))
    cache={};loaded=0;repacks=0
    for k,(hi,lo,B,j) in enumerate(items):
        z,v,_,_=res[B];plan=S.frozen(lo,hi);unique=plan['unique']
        q0=max(0,hi-max(widths));needed=set(S.heads[q0:hi][S.active[q0:hi]])
        cache={h:v for h,v in cache.items() if h in needed}
        jobs=allocate(cache,unique,pages,cap)
        if jobs is None:
            repacks+=1
            cache={};jobs=allocate(cache,unique,pages,cap)
        assert jobs is not None
        todo=sorted(jobs.items());cursor=0
        while cursor<len(todo):
            fetch=[];copy=[];off=0
            while cursor<len(todo):
                h,(pos,n)=todo[cursor];length=n*4096
                if off+length>len(S.host):break
                fetch.append((int(s.offsets[h])*4096,off,length));copy.append((pos*4096,off,length))
                off+=length;cursor+=1
            assert len(fetch)
            list(work.map(S.read_one,fetch))
            for dst,src,n in copy:
                s.device[dst:dst+n].set(S.host[src:src+n])
            cp.cuda.Stream.null.synchronize();loaded+=off
        cache.update(jobs)
        dest=np.array([cache[h][0] for h in unique],'i4')
        n=hi-lo;S.config(n);s.q.set(S.q[lo:hi])
        assert plan['counts'].sum()==z['scored_n'][j] and len(unique)==z['unique_lists'][j]
        if paired is not None:
            paired(B,j,lo,hi,plan,unique,dest,v)
        elif j==0:
            S.costs(plan,unique,dest);s.score(plan,unique,dest)
        if paired is None:
            dev=S.costs(plan,unique,dest)
            ids,ms=s.score(plan,unique,dest)
            np.testing.assert_array_equal(ids,S.answers[lo:hi])
            v['answers'][lo:hi]=ids;v['scores'][j]=[ms*1000,*dev]
        v['flow'][j]=[len(plan['counts']),int(plan['ends'][-1])]
        cp.get_default_memory_pool().free_all_blocks()
        if k%8==0 or k+1==len(items):
            print('step',k+1,'of',len(items),'loaded GiB',round(loaded/2**30,2),'GPU peak GiB',round(s.peak/2**30,3),'repacks',repacks,'elapsed',round((ns()-S.begin)/1e9,2),flush=True)
    work.shutdown()
if __name__=='__main__':
    out=Path(sys.argv[1]);L.SBS=S.SBS=widths
    if len(sys.argv)<3:
        root=out/'layout';root.mkdir();L.layout(root,'spann');limits(out)
    else:
        C.LAYOUT=Path(sys.argv[2]);S.out=out;S.begin=ns();(out/'traces').mkdir()
        S.initialize();res=S.prepare();score(res);S.finish(res)

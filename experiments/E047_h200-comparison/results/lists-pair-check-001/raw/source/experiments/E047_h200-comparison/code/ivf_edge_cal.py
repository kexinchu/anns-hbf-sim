"""T170 boundary sweep. Keep original kernels, sample counts and NVTX scope."""
from ivf_app import Work,fixture,mem,sync,HOT,RAW,cp,np,tick,Path,Spill,sys,json
from bench import Bench
Q=1024
BATCHES=(96,112,120)

def scan_job(raw,profile):
    ep=Spill(30)
    del ep.stage,ep.buf,ep.host
    ep.gq=cp.empty((256,512),'f4')
    cp.get_default_memory_pool().free_all_blocks()
    print('after index',mem(),flush=True)
    def search(i,b):
        return Bench.search(ep,i+256,b,350,512)[0]
    results=[]
    # No landing buffer is live during an isolated scan. Reserved native scratch is billed in full.
    for b in BATCHES:
        try:
            for i in range(3):search(i*b,b)
            cp.cuda.runtime.deviceSynchronize()
            t=[]
            reps=1 if profile else 3
            batches=min(16,Q//b)
            for rep in range(reps):
                for k in np.linspace(0,Q//b-1,batches,dtype=int):
                    i=int(k*b)
                    if profile:cp.cuda.nvtx.RangePush(f'ivf.{b}.short.{i}')
                    t0=tick()
                    p=search(i,b)
                    cp.cuda.runtime.deviceSynchronize()
                    elapsed=(tick()-t0)/1000
                    if profile:cp.cuda.nvtx.RangePop()
                    t.append(elapsed)
                    del p
            results.append(dict(b=b,wall_us=t,shared_raw=mem(),cupy_pool=cp.get_default_memory_pool().total_bytes(),cupy_used=cp.get_default_memory_pool().used_bytes()))
            print('scan',b,'us',np.median(t),'us/query',np.median(t)/b,'occupied',mem(),flush=True)
        except (RuntimeError,MemoryError) as e:
            print('native batch limit',b,repr(e),flush=True)
            break
    (raw/('profile-scan.json' if profile else 'scan.json')).write_text(json.dumps(results,indent=1))
    assert [m["b"] for m in results]==list(BATCHES)

def app_job(raw,scan,profile):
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
    for b in BATCHES:
        def trial():
            rows=[]
            capacity=max(np.unique(h[h>=HOT]//8).size for h in short[:256//b*b].reshape(-1,b,512))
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

if __name__=='__main__':
    raw=Path(sys.argv[1])
    if sys.argv[2]=='scan':scan_job(raw,sys.argv[3]=='profile')
    else:app_job(raw,Path(__file__).resolve().parents[1]/'results/ivf-scan-002/raw',sys.argv[3]=='profile')

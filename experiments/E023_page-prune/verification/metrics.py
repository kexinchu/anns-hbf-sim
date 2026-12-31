"""T065. Verify all outputs and optionally feed the independent heap for full timing reconstruction."""
from clock import *
from check_bills import price,same,capacity
from concurrent.futures import ThreadPoolExecutor
def check(gpu,raw,which):
    by=price(gpu,raw)
    z=np.load(guard(raw/'timeline.npz'))
    grid=rows(guard(raw/'grid.csv'))
    assert len(grid)==len(by) and set(z.files)=={r['key']+s for r in grid for s in ('','_meta','_work','_stat')}
    old=np.load(guard(PRE/'timeline.npz'))
    oldgrid={(r['ref_run'],r['path']):r for r in rows(guard(PRE/'grid.csv')) if r['case']=='parallel_cold'}
    master=np.load(FIX/'trace.npz')
    fixed=int(trace[:,18].max()-master['fixed_buffers'].sum())
    peak=int(trace[ix,13].max())
    base=fixed+(4096<<20)+3*30_000_000+28*(4*CAP-peak)+(44<<20)
    jobs=[]
    for r in grid:
        run,path,case,mode=[r[k] for k in ('ref_run','path','case','mode')]
        k=r['key'];o=oldgrid[run,path]
        group=by.pop((run,path,case,mode))
        a=[group[i,j] for i in ix for j in [0,1]]
        def vector(field):return np.array([float(v[field]) for v in a])
        def cost(field):return vector(field+'_ms')
        def us(field):return cost(field).sum()*1000/32
        log,meta,work,stats=[z[k+s] for s in ('','_meta','_work','_stat')]
        assert log.shape==(64,28) and meta.shape==(32,10) and work.shape==(64,6) and stats.shape==(2,10)
        if case=='base':
            np.testing.assert_array_equal(log[:,:26],old[o['key']])
            np.testing.assert_array_equal(stats,old[o['key']+'_stat'])
        front=(cost('front')+cost('prep'))[::2]
        eqt(meta[:,4],.010+front);eqt(meta[:,6],cost('feedback')[1::2]);eqt(meta[:,7],cost('prep')[::2])
        assert np.array_equal(meta[:,5],vector('gated')[::2]) and np.all(meta[:,8]==0)
        np.testing.assert_array_equal(meta[:,9],np.tile(np.arange(0,32,2),2))
        np.testing.assert_array_equal(meta[:,1:3],vector('pages').reshape(32,2))
        eqt(work,np.column_stack([cost('cq'),cost('free'),cost('tail'),np.zeros(64),cost('busy'),np.zeros(64)]))
        lat=[];dur=[];labels=ix.reshape(2,16)
        row_counts=vector('rows').reshape(2,32).sum(1)
        physical_bytes=vector('lanes').reshape(2,32).sum(1)*1024
        for rep in (0,1):
            batches=slice(rep*16,rep*16+16)
            parts=slice(rep*32,rep*32+32)
            y=log[parts];m=meta[batches];w=work[parts];st=stats[rep]
            count=np.cumsum(m[:,1:3].sum(1))
            np.testing.assert_array_equal(m[:,3],np.r_[0,count[:-1]])
            l,t,ordered=dispatch(rep,y,m,w)
            lat.append(l);dur.append(t)
            eqt(t,st[0]);eqt(t,st[2:5].sum())
            assert 0<=st[9]<=st[1]<=t and 0<=st[5]<=st[1]*20_000 and 0<st[7]<=20_000 and st[6]<=2*CAP
            assert st[8]==count[-1] and tick(st[9])==physical_bytes[rep]
            np.testing.assert_array_equal(ordered[:,15],vector('scored')[parts])
            selected=(case==mode and run=='confirm-001' and (path=='span' or which=='both'))
            if (selected and which!='none') or which=='all' or k==which:
                jobs.append((rep,gpu,mode,path,ordered,st))
        elapsed=sum(dur)
        lat=np.array(lat)
        size=base+(60_000_000 if path=='span' else 0)
        assert abs(size-float(o['vram_gib'])*2**30)<1
        static,scratch=capacity(mode,path)
        gib=(size+static+scratch)/2**30
        assert r['status']==('ok' if gib<=7 and lat.mean(1).max()<=10 else 'fail')
        rates=row_counts*1024/dur/1e6
        metric=dict(vram_gib=gib,index_bytes=static,workspace_bytes=scratch,recall=19470/20480,
          pages_q=vector('pages').sum()/2048,scored_q=vector('scored').sum()/2048,rows_q=row_counts.sum()/2048,
          qps=2048000/elapsed,qps0=1024000/dur[0],qps1=1024000/dur[1],mean_ms=lat.mean(),
          mean0=lat[0].mean(),mean1=lat[1].mean(),p99_ms=np.percentile(np.repeat(lat,64),99),
          wire_gbs=physical_bytes.sum()/elapsed/1e6,useful_gbs=row_counts.sum()*1024/elapsed/1e6,
          bw0=rates[0],bw1=rates[1],equiv_gbs=68_008_274*1024/elapsed/1e6,
          avg_qd=stats[:,5].sum()/elapsed,max_qd=stats[:,7].max(),front_us=front.mean()*1000,
          extra_us=us('extra'),feedback_us=us('feedback'),cq_us=us('cq'),tail_us=us('tail'),score_us=us('free'),
          wait_us=log[:,11].sum()*1000/32,contention_us=log[:,12].sum()*1000/32,wall_us=elapsed*1000/32)
        same(r,**metric)
        assert abs(metric['wall_us']-10-sum(metric[x+'_us'] for x in ('front','feedback','cq','tail','score','wait','contention')))<.0001
        if case==mode and run=='confirm-001':print(k,*[round(metric[v],4) for v in ('qps','mean_ms','p99_ms','useful_gbs','wire_gbs')])
    assert not by
    print('PASS',len(grid),'W2 dispatch, timelines, 7 GiB/10 ms limits and metrics',flush=True)
    if jobs:
        slots(gpu);load()
        with ThreadPoolExecutor(max_workers=2) as ex:
            total=0
            for task,n in zip(jobs,ex.map(lambda args:media(*args),jobs)):
                total+=n
                print('PASS heap',task[0],task[2],task[3],n,flush=True)
        print('PASS independent media events',total,'issued pages over',len(jobs),'passes')
if __name__=='__main__':
    check(E/'results'/sys.argv[1]/'raw',E/'results'/sys.argv[2]/'raw',sys.argv[3] if len(sys.argv)>3 else 'span')

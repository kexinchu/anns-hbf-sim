"""Recheck supplementary intact B64 batches selected by positive frozen threshold."""
from clock import *
from concurrent.futures import ThreadPoolExecutor

def check(gpu,sim):
    full=np.load(guard(sim/'timeline.npz'))
    grid={r['mode']:r['key'] for r in rows(guard(sim/'grid.csv')) if r['ref_run']=='confirm-001' and r['case']==r['mode']}
    clean=np.load(E/'analysis/clean.npz')
    metrics=rows(E/'analysis/clean.csv')
    assert len(metrics)==len(grid)==6
    z=np.load(V/'independent.npz')
    subset=np.flatnonzero((z['tau'].reshape(32,64)>0).all(1))
    assert len(subset)==28 and set(range(32))-set(subset)=={7,14,23,30}
    stats=z['stats'][subset,:,:,0]
    oracle=np.load(A/'oracle.npz')['final'].astype('i4').reshape(32,64,10)[subset]
    truth=np.load(DB/'30m.gt.npy')[256:1280].reshape(16,64,10)[subset%16]
    hits=(oracle[:,:,:,None]==truth[:,:,None,:]).any(3).sum()
    tasks=[]
    for r in metrics:
        m=r['mode'];k=grid[m]
        log,meta,work,summary=(clean[m+s] for s in ('','_meta','_work','_stat'))
        assert (log.shape,meta.shape,work.shape,summary.shape)==((56,28),(28,10),(56,6),(2,10))
        original=full[k+'_meta'][subset]
        assert np.array_equal(np.delete(original,[3,9],axis=1),np.delete(meta,[3,9],axis=1))
        assert np.array_equal(work,full[k+'_work'].reshape(32,2,6)[subset].reshape(56,6))
        elapsed=0;lat=[]
        for rep in (0,1):
            batches=slice(rep*14,(rep+1)*14)
            parts=slice(rep*28,(rep+1)*28)
            keep=subset[batches]
            a=meta[batches]
            np.testing.assert_array_equal(a[:,3],np.r_[0,np.cumsum(a[:,1:3].sum(1))[:-1]])
            np.testing.assert_array_equal(a[:,9],np.arange(0,28,2))
            v,duration,ordered=dispatch(rep,log[parts],a,work[parts],keep)
            eqt(duration,summary[rep,0])
            assert v.mean()<=10
            tasks.append((rep,gpu,m,'span',ordered,summary[rep],keep))
            elapsed+=duration;lat.append(v)
        totals=stats[:,:,modes.index(m)].sum((0,1));n=64*len(subset)
        assert totals[0]==summary[:,8].sum() and totals[3]*1024==tick(summary[:,9].sum())
        same(r,qps=1000*n/elapsed,mean_ms=np.mean(lat),p99_ms=np.percentile(np.repeat(lat,64),99),
             useful_gbs=totals[1]*1024/elapsed/1.e6,wire_gbs=totals[3]*1024/elapsed/1.e6,
             pages_q=totals[0]/n,recall=hits/(10*n),mean0=np.mean(lat[0]),mean1=np.mean(lat[1]))
    print('PASS reduced traces,',hits,'hits in',10*n,'answers, W2 work and all metrics',flush=True)
    slots(gpu);load()
    with ThreadPoolExecutor(max_workers=2) as ex:
        total=sum(ex.map(lambda args:media(*args),tasks))
    print('PASS independent media',total,'issued pages over',len(tasks),'passes')
if __name__=='__main__':check(*(raw(k) for k in sys.argv[1:]))

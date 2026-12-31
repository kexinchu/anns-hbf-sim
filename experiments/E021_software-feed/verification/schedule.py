"""T057 reconstruct GPU dispatch and end-to-end batch latency from actual groups."""
from clock_check import *
from ledger import projected
@lru_cache(maxsize=1)
def old():return np.load(E18/'pieces.npz'),projected()
def dispatch(rep,grain_mib,pool_mib,w,a,front=None,counts=None):
    inputs,p=old()
    ids=labels.reshape(2,16)[rep]
    ns=d[ids,13] if counts is None else counts
    count=np.ceil(ns/(grain_mib*256)).astype(int)
    groups=inputs[f'geometric_64_{grain_mib}']
    blocks=[a[a[:,0]==i] for i in ids]
    first=np.array([b[0] for b in blocks]);last=np.array([b[-1] for b in blocks])
    b=np.vstack(blocks)
    assert len(a)==len(b)==count.sum()
    np.testing.assert_array_equal(b[:,1],np.concatenate([np.arange(n) for n in count]))
    for k in (2,3,4,5):
        eqt(b[:,k],np.repeat(first[:,k],count))
    assert np.all(b[:,13]>=b[:,14]) and np.all(b[:,13]<=pool_mib*256) and np.all(b[:,24]<=20000)
    assert np.all(first[:,5]>=first[:,4]) and np.all(first[:,3]>=first[:,2])
    assert np.all(b[:,8]>=b[:,7]) and np.all(b[:,9]>=b[:,8]) and np.all(b[:,10]>=b[:,9])
    # A ready later group cannot jump over a preceding group in that batch.
    eligible=np.concatenate([np.maximum.accumulate(x[:,6]) for x in blocks])
    ordered=np.argsort(eligible,kind='stable')
    np.testing.assert_array_equal(b[ordered],a)
    # Find the next nonpreemptive GPU stage using only publication eligibility and releases.
    eqt(first[:,2],np.r_[np.zeros(w),np.sort(last[:,10])[:-w]])
    now=0.;n=0
    for y,r in zip(eligible[ordered],a):
        while n<len(ids) and first[n,2]<=now and y>now:
            eqt(first[n,3],now);now=first[n,4];n+=1
        eqt(max(y,now),r[7])
        eqt(r[7]-now,r[11])
        now=r[10]
    assert n==len(ids)
    np.testing.assert_array_equal(last[:,25],ns)
    if front is not None:eqt(first[:,4]-first[:,3],front)
    return last[:,10]-first[:,2],now,b
def rates(rep,grain,ordered):
    g,p=old()
    ids=labels.reshape(2,16)[rep]
    raw=g[f'geometric_64_{grain}']
    costs=np.vstack([raw[raw[:,0]==i] for i in ids])
    np.testing.assert_array_equal(ordered[:,[0,1,14,15]],costs[:,[0,1,5,11]])
    eqt(ordered[:,8]-ordered[:,7],costs[:,6])
    eqt(ordered[:,16:18],costs[:,7:9])
    eqt(ordered[:,9]-ordered[:,8],ordered[:,16]+ordered[:,12],2)
    eqt(ordered[:,10]-ordered[:,9],costs[:,9])
    eqt(ordered[:,18],(ordered[:,1]==0)*costs[:,3])
    eqt(ordered[:,20],costs[:,13]+costs[:,14])
    eqt(ordered[:,21:23],costs[:,15:17])
def anchors():
    source=np.load(E20/'timeline.npz')
    for k in ('full','span'):
        key=k+'_main_0_0_0_1'
        oldrow=next(r for r in rows(E20/'grid.csv') if r['key']==key)
        elapsed=0;lat=[]
        for rep,a in enumerate(np.split(source[key],2)):
            dates,t,b=dispatch(rep,2048,4096,2,a,source[key+'_inputs'][16*rep:16*rep+16,4])
            rates(rep,2048,b);elapsed+=t;lat.extend(dates)
        np.testing.assert_allclose([2048000/elapsed,np.mean(lat),np.percentile(np.repeat(lat,64),99)],
            [float(oldrow[v]) for v in ['qps','mean_ms','p99_ms']],rtol=1.e-12)
        print('PASS old',k,2048000/elapsed,np.mean(lat),np.percentile(np.repeat(lat,64),99))
if __name__=='__main__':anchors()

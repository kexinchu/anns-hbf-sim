"""Independent event checks. IT/counters are reconstructed from original physical slots."""
from ref import *
HZ=3_000_000_000
def tick(v):return np.rint(np.asarray(v)*HZ).astype('i8')
def eqt(a,b,slack=1):
    d=np.max(np.abs(tick(a)-tick(b)))
    assert d<=slack,(d,slack,a,b)
@lru_cache(None)
def load():
    lib=getlib('check_clock.cpp');fn=lib.verify
    fn.argtypes=[ct.c_int]+[ct.c_void_p]*8;fn.restype=None
    return fn
@lru_cache(None)
def slots(gpu):
    mask=np.memmap(guard(gpu/'masks.u8'),'u1','r').reshape(5,-1)
    refs=np.memmap(guard(gpu/'refs.u16'),'<u2','r').reshape(mask.shape)
    cuts=np.r_[0,np.cumsum(trace[ix,13])]
    assert np.array_equal(cuts,np.load(guard(gpu/'trace.npz'))['cuts'])
    return mask,refs,cuts
def media(rep,gpu,mode,path,ordered,stat):
    m,r,cuts=slots(gpu)
    first=rep*16
    ix_mode=['base','tri','pca','tri_fb','pca_fb'].index(mode)
    tab=np.array([0]+[t.bit_length()-(t&-t).bit_length()+1 for t in range(1,16)],'u1')
    groups=[];batches=[];events=[]
    # Reorder by first visibility, so gated second slabs never bypass another batch's first.
    seq=np.argsort(ordered[:,4],kind='stable')
    y=ordered[seq]
    for rank,k in enumerate(seq):
        batch,part=divmod(int(k),2)
        b=first+batch
        assert y[rank,0]==ix[b] and y[rank,1]==part
        s=slice(cuts[b]+part*CAP,min(cuts[b+1],cuts[b]+(part+1)*CAP))
        pg=pages(ix[b])[part*CAP:(part+1)*CAP]
        mask=m[ix_mode,s];rr=r[ix_mode,s]
        live=mask>0
        np.testing.assert_array_equal(live,rr>0)
        groups.append([pg[live],rr[live],tab[mask[live]]])
        batches.append(batch)
        for kind,j in enumerate([4,8,9,10]):
            events.append((tick(y[rank,j]),kind,rank))
    batches=np.array(batches,'i4')
    p,refs,w=[np.concatenate(a) for a in zip(*groups)]
    end=np.r_[0,np.cumsum([len(g[0]) for g in groups])].astype('i4')
    del groups
    assert path in ['span','full']
    if path=='full':w.fill(4)
    events=np.array(sorted(events),'i8')
    out=np.zeros((len(y),8),'i8')
    obs=np.zeros(10,'i8')
    args=[batches,end,p,refs,w,events,out,obs]
    assert all(t.flags.c_contiguous for t in args)
    load()(len(y),*(t.ctypes.data for t in args))
    np.testing.assert_array_equal(out[:,:2],tick(y[:,[26,6]]))
    np.testing.assert_array_equal(out[:,2:6],y[:,[25,13,24,15]])
    np.testing.assert_array_equal(np.diff(end),y[:,14])
    free,busy=tick(y[:,16]),tick(y[:,17])
    extra=np.floor((1.-free/busy)*(out[:,7]-out[:,6])+.5).astype('i8')
    np.testing.assert_array_equal(extra,tick(y[:,12]))
    np.testing.assert_array_equal(obs[6:9],stat[6:9])
    ind=[0,1,2,3,4,5,9]
    np.testing.assert_allclose(obs[ind],stat[ind]*HZ,atol=1,rtol=3e-14)
    return int(obs[8])
def dispatch(rep,y,meta,work):
    # GPU dispatched in ready order. Admit a new head search only when no older slab is ready.
    labels=ix[rep*16:rep*16+16]
    ordered=np.vstack([y[y[:,0]==u] for u in labels])
    assert ordered.shape==y.shape==(32,28)
    assert np.array_equal(ordered[:,1],np.tile([0,1],16))
    assert np.array_equal(labels,meta[:,0])
    a,b=ordered[::2],ordered[1::2]
    np.testing.assert_array_equal(a[:,[2,3,5]],b[:,[2,3,5]])
    np.testing.assert_array_equal(ordered[:,14],meta[:,1:3].ravel())
    np.testing.assert_array_equal(b[:,25],meta[:,1:3].sum(1))
    assert ((ordered[:,26]>=ordered[:,4])&(ordered[:,6]>=ordered[:,26])).all()
    assert (a[:,26]==a[:,5]).all() and (b[:,26]>=a[:,26]).all()
    eqt(a[:,2],np.r_[0,0,np.sort(b[:,10])[:-2]])
    eqt(a[:,4]-a[:,3],meta[:,4]);eqt(a[:,27],meta[:,6]);eqt(b[:,27],0.)
    eqt(b[:,4],np.where(meta[:,5],a[:,10]+meta[:,6],a[:,4]))
    eqt(ordered[:,8]-ordered[:,7],work[:,0]+work[:,3])
    eqt(ordered[:,10]-ordered[:,9],work[:,2])
    eqt(ordered[:,16],work[:,1]);eqt(ordered[:,17],np.maximum(work[:,1],work[:,4]))
    eqt(ordered[:,9]-ordered[:,8],ordered[:,16]+ordered[:,12])
    ready=np.maximum.accumulate(ordered[:,6].reshape(16,2),axis=1).ravel()
    seq=np.argsort(ready,kind='stable')
    np.testing.assert_array_equal(ordered[seq],y)
    now=0;n=0
    for t,row in zip(tick(ready[seq]),y):
        while n<len(a) and tick(a[n,2])<=now<t:
            assert tick(a[n,3])==now
            now=tick(a[n,4]);n+=1
        assert tick(row[7])==max(int(t),now)
        assert tick(row[11])==tick(row[7])-now
        now=tick(row[10])+tick(row[27])
    assert n==16
    return b[:,10]-a[:,2],now/HZ,ordered

"""T076. Independently recompute each 10th radius and its threshold offer."""
from independent_route import *
from common import same
def verify(rid):
    o=np.load(A/'oracle.npz');st=np.load(S/'staged/p35.npz')
    ids=np.memmap(S/'posting_ids.i32','<i4','r')
    off=np.load(S/'directory.npz')['record_offsets'].astype('i4')
    rank=st['selected_heads'];on=st['active']
    d=o['heads'].astype('f8');h=np.sqrt(d)
    radii=np.memmap(guard(INDEX/'radius.f16'),'<f2','r')
    tenth=np.full(len(off)-1,np.inf,'f2')
    for i in np.flatnonzero(np.diff(off)>=10):
        a,z=off[i:i+2]
        # Use a total ordering on nonnegative binary16. Verify the witnesses
        # represent ten distinct vector IDs within each eligible list.
        v=radii[a:z].view('<u2')
        assert v.max()<31744
        k=np.argsort(v,kind='stable')[:10]
        assert len(np.unique(ids[a:z][k]))==10
        tenth[i]=radii[a+k[-1]]
    tau=d[:,9]
    final=(o['final'][:,-1]>>32).astype('u4').view('f4')
    offers=np.where(on,(h+tenth[rank].astype('f8')+.003)**2+.0001,np.inf)
    upper=np.minimum(tau,[offers[:,0],offers.min(1)])
    assert (upper>=final).all()
    print('PASS all lists',len(tenth),'eligible',np.isfinite(tenth).sum(),'triggered',(upper<tau).sum(1),
          'misses',(upper<final).sum(1),'rank1 inactive',(~on[:,0]).sum(),flush=True)
    if rid=='dry':return
    raw=E/'results'/rid/'raw'
    z=np.load(guard(raw/'tight.npz'))
    np.testing.assert_array_equal(tenth,z['r10'])
    np.testing.assert_allclose(upper,z['upper'],rtol=1e-12,atol=1e-12)
    print('PASS archived upper & r10')
    membership=mapping(ids,off)[1][ids]>>2
    n=np.diff(off)[rank]*on;prefix=np.r_[0,np.cumsum(n.ravel())]
    wins=np.unpackbits(o['final_candidates'],count=int(prefix[-1]),bitorder='little')
    # Bit j+3c records a surviving page, where c separates ordinary vs zero.
    binned=np.zeros(64,'i8')
    dropped=np.zeros((2048,2,4),'i8')
    for b in range(32):
        mask=np.zeros(7500000,'u1')
        for i in range(b*64,(b+1)*64):
            shift=3*int(tau[i]==0)
            extra=upper[:,i]<tau[i]
            fixed=(1+2*int(not extra[0])+4*int(not extra[1]))<<shift
            for j in np.flatnonzero(on[i]):
                key=rank[i,j];a,z=off[key:key+2];p=membership[a:z]
                mask[p]|=fixed
                for k in np.flatnonzero(extra):
                    # Equivalent annulus; test widened radius endpoints in f64.
                    t=np.sqrt(upper[k,i]+.0001)+.003
                    rr=radii[a:z].astype('f8')
                    keep=(rr>=h[i,j]-t)&(rr<=h[i,j]+t)
                    idx=i*35+j
                    v=wins[prefix[idx]:prefix[idx+1]]
                    nskip=(~keep).sum()
                    dropped[i,k]+=[not keep.any(),0<nskip<len(p),int(nskip),int(v[~keep].sum())]
                    mask[p[keep]]|=np.uint8(2<<(int(k)+shift))
        binned+=np.bincount(mask,minlength=64)
    assert dropped[:,:,3].sum()==0
    summary=rows(guard(raw/'summary.csv'));assert len(summary)==6
    for row in summary:
        c=GROUPS.index(row['cohort']);k=['nearest','active35'].index(row['mode'])
        ok=[tau>=0,tau>0,tau==0][c];t=(upper[k]<tau)&ok
        bits=[9,1,8][c]
        pages=[int(binned[(np.arange(64)&(bits<<i))!=0].sum()) for i in [0,k+1]]
        a,b,d,v=dropped[ok,k].sum(0)
        same(row,queries=ok.sum(),triggered=t.sum(),batches=t.reshape(32,64).any(1).sum(),
             whole=a,partial=b,records=d,misses=v,saved_pages=pages[0]-pages[1],pages_before=pages[0])
        if c==1:print(row['mode'],'ordinary',int(t.sum()),'triggered, saved',d,'refs',pages[0]-pages[1],'pages')
    print('PASS all six rows, zero final threshold misses')
if __name__=='__main__':verify(sys.argv[1])

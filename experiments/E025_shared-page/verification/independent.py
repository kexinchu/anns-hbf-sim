"""T073. Rebuild E004 slots, sample exact intervals, evaluate every accessed pair, and archive only sufficient statistics."""
from common import *
from concurrent.futures import ThreadPoolExecutor

def mapping(post,off):
    signature=np.full(N,2**51-1,'u8')
    for h in range(len(off)-2,-1,-1):
        ids=post[off[h]:off[h+1]]
        signature[ids]=(signature[ids]>>17)|np.uint64(h<<34)
    inv=np.argsort(signature,kind='stable').astype('i4')
    pos=np.empty(N,'i4')
    pos[inv]=np.arange(N,dtype='i4')
    assert digest(pos)==read(exp(4)/'results/layout-001/raw/input-sha256.json')['tuple-slot']
    return inv,pos

def check_sample(inv,basis,code,box):
    op2=np.linalg.eigvalsh(basis.astype('f8')@basis.astype('f8').T).max()
    assert op2<1.0001
    original=np.memmap(guard(INDEX/'index.bin'),'u1','r').reshape(N,56)
    for a in range(0,N,250000):
        s=slice(a,a+250000)
        assert np.array_equal(original[inv[s]],code[s])
    sample=np.sort(np.random.default_rng(25073).choice(N//4,2048,replace=False))
    phys=(sample[:,None]*4+np.arange(4)).ravel()
    fd=os.open(DB/'30m.f16',os.O_RDONLY)
    os.posix_fadvise(fd,0,0,os.POSIX_FADV_RANDOM)
    raw=b''.join(os.pread(fd,1024,int(v)*1024) for v in inv[phys])
    os.close(fd)
    x=np.frombuffer(raw,'<f2').reshape(-1,512).astype('f8')
    u=x@basis.astype('f8').T
    b=box[sample].astype('i4')
    # Verify minimal outward bins, not just containment.
    bins=np.floor(256*u).clip(-128,127).astype('i4').reshape(-1,4,96)
    np.testing.assert_array_equal(b[:,0],bins.min(1))
    np.testing.assert_array_equal(b[:,1],bins.max(1))
    lo=np.where(b[:,0]==-128,-2,b[:,0]/256)
    hi=np.where(b[:,1]==127,2,(b[:,1]+1)/256)
    assert (u>=lo.repeat(4,0)).all() and (u<=hi.repeat(4,0)).all()
    packed=code[phys]
    z=((packed[:,:48,None]>>np.array([0,4]))&15).reshape(-1,96)-8
    scale,eps=packed[:,48:].copy().view('<f4').T
    slack=eps-np.linalg.norm(u-scale[:,None]*z,axis=1)
    assert slack.min()>0
    print('PASS all',len(code),'codes,',len(sample),'boxes,',len(phys),'rows, ||P||²',op2,'min slack',slack.min(),flush=True)
    return np.array([op2,len(sample),slack.min()])

def run(index,target=None):
    post=np.memmap(S/'posting_ids.i32','<i4','r')
    off=np.load(S/'directory.npz')['record_offsets'].astype('i4')
    st=np.load(S/'staged/p35.npz')
    heads=st['selected_heads'];on=st['active']
    q=np.ascontiguousarray(np.load(ROOT/'build/laion-ivf/graph-v1/query.npy')[:1024],dtype='f4')
    o=np.load(A/'oracle.npz')
    t=np.ascontiguousarray((o['seed'][:,-1]>>32).astype('u4').view('f4'))
    np.testing.assert_array_equal(t,o['heads'][:,9])
    z=np.flatnonzero(t==0)
    np.testing.assert_array_equal(z,[471,952,1495,1976])
    assert (q[471].view('u4')==q[952].view('u4')).all()
    assert np.unique(q.view('u4'),axis=0).shape[0]==1023 and ((o['heads'][z]==0).sum(1)==11).all()
    assert np.count_nonzero((heads[:1024]!=heads[1024:]).any(1))==6
    assert (np.diff(np.sort(heads,axis=1),axis=1)>0).all()
    sizes=(np.diff(off)[heads]*on).sum(1)
    cuts_ref=np.r_[0,np.cumsum(sizes)]
    assert cuts_ref[-1]==80870579
    viable=np.unpackbits(o['seed_candidates'],count=int(cuts_ref[-1]),bitorder='little')
    inv,pos=mapping(post,off)
    basis=np.load(guard(INDEX/'basis.npy'))
    assert basis.dtype=='f4' and basis.flags.c_contiguous
    code=np.memmap(guard(index/'page.bin'),'u1','r').reshape(N,56)
    box=np.memmap(guard(index/'box.i8'),'i1','r').reshape(N//4,2,96)
    sample=check_sample(inv,basis,code,box)
    del inv
    fn=lib(V/'exact.cpp').audit
    fn.argtypes=[ct.c_int,ct.c_int]+14*[ct.c_void_p];fn.restype=None
    stats=np.zeros((32,2,6,3,10),'i8')
    per_query=np.zeros((32,6,64,2),'i8')
    digests=np.empty((32,2,6,3),'U64')
    def replay(b):
        batch=slice(b*64,(b+1)*64)
        row=slice(cuts_ref[64*b],cuts_ref[(b+1)*64])
        active_heads=heads[batch][on[batch]].astype('i4')
        records=np.concatenate([post[off[h]:off[h+1]] for h in active_heads])
        origin=np.repeat(active_heads,np.diff(off)[active_heads])
        owners=np.repeat(np.arange(64,dtype='u1'),sizes[batch])
        p=pages(ix[b]);masks=np.empty((6,len(p)),'u1');refs=np.empty_like(masks,dtype='u2')
        assert len(origin)==len(owners)==len(records)==row.stop-row.start
        args=[p,pos[records],origin,owners,viable[row],q[(b%16)*64:(b%16+1)*64],basis,t[batch],
              code,box,masks,refs,stats[b],per_query[b]]
        assert all(x.flags.c_contiguous for x in args)
        fn(len(p),len(origin),*(x.ctypes.data for x in args))
        for j,s in enumerate([slice(0,C),slice(C,len(p))]):
            for k,(mask,count) in enumerate(zip(masks,refs)):
                digests[b,j,k]=[digest(p[s]),digest(mask[s]),digest(count[s])]
            np.testing.assert_array_equal(masks[0,s],masks[1,s])
            np.testing.assert_array_equal(refs[0,s],refs[1,s])
            assert (stats[b,j,:,0,0]==stats[b,j,:,1:,0].sum(1)-stats[b,j,:,0,8]).all()
            assert (stats[b,j,:,0,2]==stats[b,j,:,1:,2].sum(1)).all()
        assert stats[b,:,0,0,2].sum()==len(records)
        assert np.array_equal(stats[b,:,:,0,4].sum(0),per_query[b,:,:,0].sum(1))
        return b
    with ThreadPoolExecutor(2) as pool:
        for b in pool.map(replay,range(32)):
            if b%4==3:print('PASS',b+1,'batches',flush=True)
    assert stats[:,:,0,0,0].sum()==cuts[-1] and stats[:,:,0,0,1].sum()==68008274
    data=dict(stats=stats,per_query=per_query,tau=t,digests=digests,sample=sample)
    if target:
        with (V/target).open('xb') as f:np.savez_compressed(f,**data)
    else:
        prior=np.load(V/'independent.npz')
        for name,x in data.items():np.testing.assert_array_equal(x,prior[name])
    print('PASS all',len(viable),'list references, including',viable.sum(),'viable')
    print('all,ordinary,zero totals by mode',stats.sum((0,1)))

if __name__=='__main__':run(raw(sys.argv[1]),*sys.argv[2:])

"""Verify the full tuple/radius ordering, per-list group counts and sample distance intervals."""
from common import *
def check(layout,write):
    post=np.memmap(S/'posting_ids.i32','<i4','r')
    db=np.load(S/'directory.npz');off=db['record_offsets'].astype('i4')
    r=np.memmap(guard(INDEX/'radius.f16'),'<u2','r')
    inv=np.memmap(guard(layout/'inverse.i32'),'<i4','r')
    codes=np.memmap(guard(layout/'bands.u8'),'u1','r').reshape(-1,8)
    assert len(post)==len(r)==len(codes)==off[-1]==82_527_928 and len(inv)==N
    # Tuple order in E004, and the smallest owner's radius. Radius bytes
    # compare as unsigned integers because half values are nonnegative.
    sig=np.full(N,(1<<51)-1,'u8');primary=np.full(N,65535,'u2')
    for h in range(len(off)-2,-1,-1):
        sel=slice(off[h],off[h+1]);m=post[sel]
        sig[m]=(sig[m]>>17)|np.uint64(h<<34);primary[m]=r[sel]
    assert np.all(r<31744)
    old_inverse=np.argsort(sig,kind='stable').astype('i4')
    def position(ids):
        p=np.empty(N,'i4');p[ids]=np.arange(N,dtype='i4')
        return p
    old=position(old_inverse)
    assert digest(old)==read(exp(4)/'results/layout-001/raw/input-sha256.json')['tuple-slot']
    # Independently sort the radius first, then use a stable lookup by tuple.
    order=np.argsort(primary,kind='stable').astype('i4')
    pre=order[np.argsort(sig[order],kind='stable')]
    del order
    np.testing.assert_array_equal(sig[old_inverse],sig[pre])
    first=pre[::4];key=((sig[first]>>34)<<16)|primary[first]
    rank=np.argsort(key,kind='stable').astype('i4')
    np.testing.assert_array_equal(pre.reshape(-1,4)[rank].ravel(),inv)
    perm=np.empty_like(rank);perm[rank]=np.arange(len(rank))
    result={'perm_sha256':digest(perm),'layout':layout.parent.name,
            'different_id_positions':int(np.count_nonzero(old_inverse!=inv)),
            'changed_page_order':int(np.count_nonzero(rank!=np.arange(len(rank)))),
            'changed_before_page_permutation':int(np.count_nonzero(pre!=old_inverse))}
    # Order-independent page membership, excluding pages only moved as a unit.
    result['changed_page_members']=int(np.count_nonzero(np.ptp((old[inv]>>2).reshape(-1,4),axis=1)))
    result['different_members_by_slot']=int(np.count_nonzero((np.sort(pre.reshape(-1,4),axis=1)!=np.sort(old_inverse.reshape(-1,4),axis=1)).any(1)))
    del key,rank,primary,sig,first,pre,old_inverse
    new=position(inv);counts=np.zeros((2,7,len(off)-1),'i4')
    code=lib(V/'groups.cpp')
    fn=code.groups;fn.argtypes=[ct.c_int]+[ct.c_void_p]*5;fn.restype=None
    fn(len(off)-1,*(x.ctypes.data for x in (off,post,old,new,counts)))
    assert (counts[:,1:]<=counts[:,:-1]).all()
    result['groups']={k:{str(p):int(n) for p,n in zip(P,g.sum(1))} for k,g in zip(('old','new'),counts)}
    check=read(guard(layout/'groups.json'))
    for k in ('old','new'):assert check[k]==result['groups'][k],(check,result)
    st=np.load(S/'staged/p35.npz')
    hs=st['selected_heads'];on=st['active']
    calls=np.bincount(hs[on],minlength=len(off)-1)
    assert calls@np.diff(off)==80_870_579
    result['calls']={k:{str(p):int(n) for p,n in zip(P,g@calls)} for k,g in zip(('old','new'),counts)}
    print('PASS layout and groups',result,flush=True)
    # Independent FP64 recomputation on original database rows.
    rng=np.random.default_rng(24069)
    sample=rng.choice(len(post),4096,replace=False)
    pivots=db['heads'][np.searchsorted(off,sample,side='right')-1]
    fd=os.open(DB/'30m.f16',os.O_RDONLY)
    os.posix_fadvise(fd,0,0,os.POSIX_FADV_RANDOM)
    def take(ids):
        return np.frombuffer(b''.join(os.pread(fd,1024,1024*int(i)) for i in ids),'<f2').reshape(-1,512).astype('f8')
    delta=take(post[sample])-take(pivots);os.close(fd)
    err=np.abs(np.linalg.norm(delta,axis=1)-r[sample].view('f2').astype('f8'))
    norm=np.linalg.norm(delta.reshape(-1,8,64),axis=2)
    b=codes[sample].astype('f8')
    viol=np.maximum.reduce([b/256-norm,np.where(b==255,-np.inf,norm-(b+1)/256),np.zeros_like(norm)])
    assert err.max()<.003 and viol.max()<1.e-4
    result.update(sampled=len(sample),max_radius_error=float(err.max()),max_band_overshoot=float(viol.max()))
    print('PASS samples',len(sample),'max radius error',err.max(),'band excess',viol.max(),flush=True)
    if write:
        if not (V/'perm.i32').exists():
            with (V/'perm.i32').open('xb') as f:f.write(perm.tobytes())
        else:assert sha(V/'perm.i32')==result['perm_sha256']
        with (V/'layout.json').open('w') as f:json.dump(result,f,indent=2);f.write('\n')
    else:
        assert result==read(V/'layout.json')
        np.testing.assert_array_equal(page_map(),perm)
if __name__=='__main__':check(raw(sys.argv[1]),'--write' in sys.argv[2:])

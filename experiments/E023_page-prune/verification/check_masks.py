"""T065. CPU filters from scratch, compare every page mask, multiplicity and Top-10."""
from ref import *
def assess(index):
    S0=json.loads((index/'summary.json').read_text())
    basis=np.load(index/'basis.npy')
    assert basis.flags.c_contiguous and basis.shape==(96,512) and basis.dtype=='f4'
    op2=np.linalg.eigvalsh(basis.astype('f8')@basis.astype('f8').T)[-1]
    assert op2<1.0001 and S0['max_norm2']<1.01 and np.linalg.norm(q,axis=1).max()<1.01
    # Verify metadata against the raw FP16 vectors, including independently sampled postings.
    radii=np.memmap(index/'radius.f16','<u2','r')
    code=np.memmap(index/'index.bin','u1','r').reshape(-1,56)
    assert code.shape==(M,56) and len(radii)==len(post)
    dbf=np.memmap(DB/'30m.f16','<f2','r').reshape(-1,512)
    rng=np.random.default_rng(23065)
    ids=rng.choice(len(post),4096,replace=False)
    cols=np.searchsorted(off,ids,side='right')-1
    pivots=dbf[db['heads'][cols]].astype('f8')
    x=dbf[post[ids]].astype('f8')
    error=abs(np.linalg.norm(x-pivots,axis=1)-radii[ids].view('f2').astype('f8'))
    assert error.max()<.003
    packed=code[post[ids]]
    coeff=((packed[:,:48,None]>>np.array([0,4]))&15).reshape(len(ids),96)-8
    scale,eps=packed[:,48:].copy().view('<f4').T
    guard=eps-np.linalg.norm(x@basis.astype('f8').T-scale[:,None]*coeff,axis=1)
    assert guard.min()>0
    print('PASS rows',len(ids),'||P||^2',op2,'min err margin',guard.min(),'max radius error',error.max(),flush=True)
    return basis,radii,code
def run(index,run=None):
    basis,radii,code=assess(index)
    f=np.load(V/'oracle.npz')
    tags=['base','tri','pca','tri_fb','pca_fb','ideal_seed','ideal_fb','ideal_final','tri_oracle','pca_oracle']
    if run:
        gp=np.load(guard(run/'trace.npz'))
        keys=gp['keys']
        assert keys.shape==(32,5,3,64,10) and keys.dtype=='u8'
        for j,k in enumerate(['seed','first','final']):
            np.testing.assert_array_equal(keys[:,:,j],np.broadcast_to(f[k].reshape(32,1,64,10),keys[:,:,j].shape))
        print('PASS GPU keys x',keys.size,flush=True)
        masks=np.memmap(guard(run/'masks.u8'),'u1','r').reshape(5,-1)
        refs=np.memmap(guard(run/'refs.u16'),'<u2','r').reshape(5,-1)
        assert masks.shape==refs.shape==(5,31_143_678)
    lib=getlib('bounds.cpp')
    fn=lib.check_batch;fn.argtypes=[ct.c_void_p]*12;fn.restype=None
    pos=poses(post,off)
    ids,loc=records()
    initial=f['heads']
    updated=unpack(f['first'][:,9])
    hindsight=unpack(f['final'][:,9])
    true=np.stack([np.unpackbits(f[k+'_candidates'],count=len(ids),bitorder='little') for k in ['seed','first','final']])
    assert (true[2]<=true[1]).all() and (true[1]<=true[0]).all()
    lookup=np.empty(M//4,'i4')
    width=np.array([0]+[k.bit_length()-(k&-k).bit_length()+1 for k in range(1,16)],'u1')
    sums=np.zeros((len(tags),5),'i8')
    result=[]
    ps=0
    for b,i in enumerate(ix):
        pg=pages(i)
        n=len(pg)
        assert CAP<n<=2*CAP and (np.diff(pg)>0).all()
        lookup[pg]=np.arange(n)
        sl=slice(b*64,b*64+64)
        lo,hi=loc[b*64],loc[b*64+64]
        phys=pos[ids[lo:hi]]
        slab=lookup[phys>>2]
        assert np.array_equal(pg[slab],phys>>2)
        first=slab<CAP
        lists=np.zeros((64,35,4),'i4')
        counts=(db['counts'][h[sl]]*on[sl]).astype('i4')
        lists[:,:,0]=counts
        lists[:,:,1]=(np.cumsum(counts).reshape(64,35)-counts)
        lists[:,:,2]=off[h[sl]]
        assert counts.sum()==hi-lo
        keep=np.zeros(hi-lo,'u1');last=np.zeros_like(keep)
        args=[basis,q[(b%16)*64:(b%16+1)*64],code,radii,ids[lo:hi],lists,slab,initial[sl],updated[sl],keep,hindsight[sl],last]
        assert all(t.flags.c_contiguous for t in args)
        fn(*(t.ctypes.data for t in args))
        assert ((keep&1)==1).all() and (last[true[2,lo:hi]>0]==3).all()
        seed,after,final=true[:,lo:hi]
        feedback=np.where(first,seed,after)
        assert ((keep[seed==1]&7)==7).all() and ((keep[feedback==1]&25)==25).all()
        assert (keep[first]>>3==(keep[first]>>1)&3).all()
        keep|=(seed<<5)|(feedback<<6)|(final<<7)
        bit=(1<<(phys&3)).astype('u1')
        for j,tag in enumerate(tags):
            live=(keep&(1<<j))>0 if j<8 else (last&(1<<(j-8)))>0
            active=slab[live]
            mn=np.zeros(n,'u1')
            np.bitwise_or.at(mn,active,bit[live])
            r=np.bincount(active,minlength=n)
            assert r.max()<=768
            r=r.astype('u2')
            if run and j<5:
                np.testing.assert_array_equal(masks[j,ps:ps+n],mn)
                np.testing.assert_array_equal(refs[j,ps:ps+n],r)
            pairbytes=digest(np.packbits(live,bitorder='little'))
            for g,s in enumerate([slice(0,CAP),slice(CAP,n)]):
                mask=mn[s];rr=r[s]
                values=[np.count_nonzero(mask),rr.sum(),np.bitwise_count(mask).sum(),width[mask].sum(),np.count_nonzero((mask>0)&(mask<15))]
                sums[j]+=np.asarray(values,dtype='i8')
                result.append(dict(case=tag,batch=b,i=i,j=g,pages=values[0],refs=values[1],unique_rows=values[2],
                     lanes=values[3],partial=values[4],mask_sha=digest(mask),ref_sha=digest(rr),batch_live_sha=pairbytes))
        ps+=n
        if b%8==7:print('checked batches',b+1,flush=True)
    for tag,s in zip(tags,sums):print(tag,*s)
    assert np.array_equal(sums[0,:3],[31143678,80870579,68008274])
    if run:
        diag={(int(r['b']),r['mode'],int(r['j'])):[int(r['pages']),int(r['rows'])] for r in rows(guard(run/'limit.csv'))}
        assert diag=={(r['batch'],r['case'],r['j']):[r['pages'],r['unique_rows']] for r in result if r['case'].endswith('_oracle')}
        assert rows(V/'counts.csv')==[{k:str(v) for k,v in row.items()} for row in result]
        print('PASS all GPU physical page masks and surviving multiplicities')
    else:
        with (V/'counts.csv').open('x') as w:
            dc=csv.DictWriter(w,fieldnames=result[0]);dc.writeheader();dc.writerows(result)
if __name__=='__main__':
    run(E/'results'/sys.argv[1]/'raw',E/'results'/sys.argv[2]/'raw' if len(sys.argv)>2 else None)

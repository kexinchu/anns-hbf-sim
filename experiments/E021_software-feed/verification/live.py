"""Live diagnostic, independent ascending-head canonical order and membership check."""
from fixed import *
def slots(ids,off):
    n=30000000
    where=np.zeros(n,'u1')
    order=np.full(n,(1<<51)-1,'u8')
    for head,(start,end) in enumerate(zip(off[:-1],off[1:])):
        x=ids[start:end]
        if len(x)==0:continue
        bits=(34-17*where[x]).astype('u8')
        assert bits.max()<=34
        order[x]-=np.uint64((1<<17)-1-head)<<bits
        where[x]+=1
    result=np.empty(n,'i4')
    result[np.argsort(order,kind='stable')]=np.arange(n,dtype='i4')
    h=hashlib.sha256(result).hexdigest()
    assert h==json.loads((P/'E004_single-copy-layout/results/layout-001/raw/input-sha256.json').read_text())['tuple-slot']
    print('PASS ascending tuple map',h,flush=True)
    return result
def verify(run='online-001',front='gpu-001'):
    output=E/'results'/run/'raw'
    rec=np.load(guard(output/'online.npz'))
    raw=np.load(guard(E/'results'/front/'raw/checks.npz'))
    q=rec['answers'];assert q.shape==(1024,10) and int(rec['peak'])<=7*2**30
    frozen=np.load(X/'staged/p35.npz')['answers'][:1024]
    truth=np.load(ROOT/'build/laion-ivf/scale/data/30m.gt.npy')[256:1280]
    assert np.all(np.diff(np.sort(q,axis=1),axis=1)>0)
    def hits(a):return (a[:,:,None]==truth[:,None,:]).any(axis=2).sum(1)
    old=hits(frozen);new=hits(q)
    same=(frozen==q).all(axis=1)
    for k,z in [('old',old),('hits',new),('same',same)]:
        np.testing.assert_array_equal(rec[k],z)
    print('GT',int(old.sum()),int(new.sum()),'same',int(same.sum()),'lost',int((new<old).sum()),'gained',int((new>old).sum()),flush=True)
    trace=np.load(E16/'trace.npz')
    cursor=np.cumsum(d[:,2].astype(int))
    for k in ['rank','active','seed','n']:
        z=raw['live_'+k]
        np.testing.assert_array_equal(z[:16],z[16:])
        if k in ['rank','active']:
            k16='live_heads' if k=='rank' else 'live_active'
            saved=trace[k16]
            np.testing.assert_array_equal(z,np.stack([saved[cursor[i]-64:cursor[i]] for i in labels]))
    directory=np.load(X/'directory.npz')
    off=directory['record_offsets']
    ids=np.memmap(X/'posting_ids.i32','<i4','r')
    slot=slots(ids,off)
    hvec=directory['heads']
    for j in range(16):
        order=raw['live_rank'][j];keep=raw['live_active'][j]
        groups=[]
        for a,b,ans in zip(order,keep,q[j*64:j*64+64]):
            source=np.concatenate([ids[off[h]:off[h+1]] for h in a[b]])
            assert np.isin(ans,np.r_[hvec[a[:10]],source]).all()
            groups.append(slot[source])
        locations=np.concatenate(groups)
        grid=np.bincount(locations,minlength=30000000).reshape(-1,4)
        refs=grid.sum(1)
        pages=np.flatnonzero(refs)
        mask=(grid[pages]>0)@np.array([1,2,4,8],'u1')
        for key,a,ty in [('pages.i32',pages,'i4'),('refs.i32',refs[pages],'i4'),('mask.u8',mask,'u1')]:
            np.testing.assert_array_equal(a,np.fromfile(guard(output/f'{j}.{key}'),ty))
        np.testing.assert_array_equal(rec['counts'][j],[j,len(pages),len(locations),np.count_nonzero(grid),keep.sum()])
        assert len(pages)==raw['live_n'][j]
        del grid,refs
    print('PASS live memberships, masks, physical positions and ordered comparison',rec['counts'].sum(0))
if __name__=='__main__':verify(*sys.argv[1:])

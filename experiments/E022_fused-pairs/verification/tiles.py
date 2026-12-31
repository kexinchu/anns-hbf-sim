"""Compute original and minimum-head unique tile counts from archived E019 positions."""
from reference import *
def reference_tiles():
    data=rows(V/'reference.csv')
    with np.load(X/'staged/p35.npz') as f:
        heads=f['selected_heads']
        active=f['active']
    for b,i in enumerate(ix):
        with np.load(guard(REF/f'64_{i}.npz')) as z:
            ends=z['ends'];pos=z['pos']
        boundary=np.r_[0,ends]
        raw=np.empty((len(ends),2),np.int64)
        unique=np.empty_like(raw)
        u=0
        # Visit active heads in increasing ID order for each query. A fresh
        # row ownership epoch is assigned to each query, avoiding atomic races.
        owner=np.zeros(int(d[i,13])*4,np.uint8)
        for q in range(64):
            head=heads[64*b+q][active[64*b+q]]
            assert len(head)==len(np.unique(head))
            for k in head.argsort():
                r=u+k
                locations=pos[boundary[r]:boundary[r+1]]
                assert len(locations) and (np.diff(locations)>0).all()
                kept=locations[owner[locations]!=q+1]
                owner[locations]=q+1
                for x,dest in [(locations,raw),(kept,unique)]:
                    n=x.searchsorted(4*C)
                    dest[r]=(n,len(x)-n)
            u+=len(head)
        assert u==len(ends)
        for j in (0,1):
            ref=data[2*b+j]
            assert (int(ref['i']),int(ref['j']))==(i,j)
            assert raw[:,j].sum()==int(ref['records'])
            assert unique[:,j].sum()==int(ref['pairs'])
            assert np.all(unique[:,j]<=raw[:,j])
            yield dict(i=i,j=j,base_tiles=((raw[:,j]+63)//64).sum(),head_tiles=((unique[:,j]+63)//64).sum())
if __name__=='__main__':
    data=list(reference_tiles())
    out=csv.DictWriter(sys.stdout,fieldnames=data[0],lineterminator='\n')
    out.writeheader();out.writerows(data)

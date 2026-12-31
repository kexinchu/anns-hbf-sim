"""T076. Reconstruct complete list potential from per-list cumulative counts."""
from independent_route import *
from common import same
def verify(rid):
    raw=E/'results'/rid/'raw'
    o=np.load(A/'oracle.npz');st=np.load(S/'staged/p35.npz')
    pos=mapping(np.memmap(S/'posting_ids.i32','<i4','r'),np.load(S/'directory.npz')['record_offsets'].astype('i4'))[1]
    ids=np.memmap(S/'posting_ids.i32','<i4','r')
    off=np.load(S/'directory.npz')['record_offsets'].astype('i4')
    stages=['seed','first','final']
    data=np.load(V/'check.npz')
    tau=data['tau'];n=data['local'][:,:,0]
    a=st['active'];h=st['selected_heads']
    assert np.array_equal(n,np.diff(off)[h]*a)
    end=np.cumsum(n.ravel());gate=np.zeros((*a.shape,3),bool)
    for i,name in enumerate(stages):
        wins=np.unpackbits(o[name+'_candidates'],count=int(end[-1]),bitorder='little')
        totals=np.r_[0,np.cumsum(wins,dtype='i4')].astype('i4')
        by_list=np.diff(np.r_[0,totals[end]]).reshape(a.shape)
        gate[:,:,i]=by_list>0
        if not i:assert np.array_equal(by_list,data['local'][:,:,1])
    assert np.all(gate[:,:,1:]<=gate[:,:,:-1])
    check=np.load(guard(raw/'ceiling.npz'))
    assert np.array_equal(check['live'],gate@np.array([1,2,4]))
    # For each stage and cohort, form the union from concatenated live posting
    # slices and sort the physical page IDs. No active page map or bit votes.
    address=(pos[ids]>>2).astype('i4')
    def batch(b):
        totals=np.zeros((4,3),'i8')
        for i in range(4):
            sl=slice(b*64,b*64+64)
            chosen=(gate[:,:,i] if i<3 else a)[sl]
            sets=[]
            for z in (False,True):
                qh=h[sl][chosen&((tau[sl,None]==0)==z)]
                page=[address[off[v]:off[v+1]] for v in qh]
                sets.append(np.unique(np.concatenate(page)) if page else np.empty(0,'i4'))
            cross=np.isin(sets[1],sets[0],assume_unique=True).sum() if len(sets[1]) else 0
            totals[i]=[len(sets[0]),len(sets[1]),len(sets[0])+len(sets[1])-cross]
        return totals
    with ThreadPoolExecutor(2) as pool:counts=np.array(list(pool.map(batch,range(32))))
    assert np.array_equal(check['base'],counts[:,3]) and np.array_equal(check['stats'],counts[:,:3])
    entries=rows(guard(raw/'ceiling.csv'));assert len(entries)==27
    for r in entries:
        i=stages.index(r['threshold']);c=['ordinary','zero','all'].index(r['cohort'])
        mask=np.ones(len(tau),bool) if c==2 else ((tau==0)==bool(c))
        valid=np.ones(32,bool) if r['pass_id']=='both' else np.arange(32)//16==int(r['pass_id'])
        mask&=np.repeat(valid,64)
        dropped=a[mask]&~gate[mask,:,i]
        p=int(counts[valid,3,c].sum());s=p-int(counts[valid,i,c].sum())
        same(r,queries=mask.sum(),affected=dropped.any(1).sum(),lists=a[mask].sum(),skipped=dropped.sum(),
             records=n[mask].sum(),skipped_records=n[mask][dropped].sum(),pages=p,saved=s,saved_pct=100*s/p)
        if c==0 and r['pass_id']=='both':
            print('ordinary',r['threshold'],dropped.sum(),'skipped lists',s,'of',p,'pages',round(100*s/p,6),'%')
    print('PASS 27 ceiling rows, all 71680 query-head bitmasks, 384 batch/cohort unions')
if __name__=='__main__':verify(sys.argv[1])

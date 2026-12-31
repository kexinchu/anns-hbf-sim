"""T076. Verify T075's oracle by inverted lookup and independent physical unions."""
from independent_route import *
from common import same

def verify(rid):
    raw=E/'results'/rid/'raw'
    st=np.load(S/'staged/p35.npz');o=np.load(A/'oracle.npz');saved=np.load(V/'check.npz')
    ids=np.memmap(S/'posting_ids.i32','<i4','r')
    off=np.load(S/'directory.npz')['record_offsets'].astype('i4')
    rank=st['selected_heads'];active=st['active'];seed=o['seed'].astype('i4');final=st['answers']
    d2=o['heads'];tau=saved['tau'];local=saved['local'];n=local[:,:,0]
    pos=mapping(ids,off)[1]
    # Locate all target IDs in the entire posting file once. Then intersect
    # their head memberships with each requesting query's active ranks.
    targets=np.unique(final)
    lookup=np.full(len(pos),-1,'i4')
    lookup[targets]=np.arange(len(targets))
    loc=np.flatnonzero(lookup[ids]>=0)
    membership=lookup[ids[loc]]
    h=np.searchsorted(off[1:],loc,side='right')
    by_id=np.full((len(targets),3),-1,'i4')
    for j,x in zip(membership,h):
        by_id[j,np.count_nonzero(by_id[j]>=0)]=x
    owns=rank[:,None,:,None]==by_id[lookup[final]][:,:,None,:]
    matching=owns.any(-1)&active[:,None,:]
    covered=(final[:,:,None]==seed[:,None,:]).any(-1)
    assert (covered|matching.any(2)).all()
    r=np.where(covered,0,1+matching.argmax(2))
    prefix=r.max(1)
    assert (prefix>0).all()
    empty=(local[:,:,1]==0)&active
    assert (local[:,:,0]>0).sum()==active.sum()
    query=rows(guard(raw/'queries.csv'))
    assert len(query)==len(tau)
    for i,row in enumerate(query):
        assert int(row['q'])==i and row['cohort']==('zero' if tau[i]==0 else 'ordinary')
        assert list(map(int,row['required_ranks'].split()))==r[i].tolist()
        assert list(map(int,row['final_ids'].split()))==final[i].tolist()
        same(row,pass_id=i//1024,tau=tau[i],active_lists=active[i].sum(),
             lists_without_seed_contender=empty[i].sum(),records=n[i].sum(),oracle_prefix=prefix[i],
             retained_lists=active[i,:prefix[i]].sum(),retained_records=n[i,:prefix[i]].sum())
    print('PASS earliest ranks of all 20,480 winners. Distinct active heads in index',len(np.unique(h)),flush=True)
    summary=rows(guard(raw/'summary.csv'));pages_csv=rows(guard(raw/'pages.csv'))
    rule={'p35':(np.zeros(2048,bool),np.full(2048,35)),'oracle_prefix':(np.ones(2048,bool),prefix)}
    for gate in (0,.1,.2,.3):
        for k in (0,10):
            trigger=tau<=np.float32(gate)
            rule[f'tau{gate:g}_top{k}']=(trigger,np.where(trigger,k,35))
    names=list(rule);m=len(rule)
    # Build per-list bit flags. In each batch, union directly at original
    # physical pages, then independently decode the resulting 16-bit histogram.
    costs=np.stack([rule[t][1] for t in names],axis=1)
    bits=np.left_shift(np.uint16(1),np.arange(m,dtype='u2'))
    token=((np.arange(35)[None,:,None]<costs[:,None,:])*bits).sum(2).astype('u2')
    records=pos[ids]>>2
    pop=np.bitwise_and(np.arange(1<<m)[:,None],bits)>0
    def batch(b):
        union=np.zeros((2,7500000),'u2')
        for q in range(b*64,b*64+64):
            z=int(tau[q]==0);target=union[z]
            for j in np.flatnonzero(active[q]):
                x=rank[q,j];i=records[off[x]:off[x+1]]
                # Multiple rows on one physical page receive exactly the
                # same list token, so the repeated-index write is idempotent.
                target[i]|=token[q,j]
        out=[]
        for mask in (union[0]|union[1],union[0],union[1]):
            out.append(np.bincount(mask,minlength=1<<m)@pop)
        return out
    with ThreadPoolExecutor(2) as pool:
        counts=np.array(list(pool.map(batch,range(32))))
    assert len(pages_csv)==32*3*m and len(summary)==3*3*m
    for row in pages_csv:
        b=int(row['b']);j=names.index(row['mode']);c=GROUPS.index(row['cohort'])
        same(row,pages=counts[b,c,j],saved=counts[b,c,0]-counts[b,c,j])
    for row in summary:
        j=names.index(row['mode']);c=GROUPS.index(row['cohort']);run=row['pass_id']
        selector=np.ones(2048,bool)
        if c:selector=(tau==0)==(c==2)
        if run!='both':selector&=np.arange(2048)//1024==int(run)
        t,rank_bound=rule[row['mode']]
        keep=np.arange(35)<rank_bound[selector,None]
        lost=r[selector]>rank_bound[selector,None]
        live=(n[selector]*keep).sum();total=n[selector].sum()
        pg=counts[:,c].reshape(2,16,-1)
        pg=pg.sum((0,1)) if run=='both' else pg[int(run)].sum(0)
        same(row,queries=selector.sum(),triggered=t[selector].sum(),changed=lost.any(1).sum(),missing_ids=lost.sum(),
          seed_exact=(prefix[selector]==0).sum(),lists=active[selector].sum(),empty_at_seed=empty[selector].sum(),
          retained_lists=(keep&active[selector]).sum(),records=total,retained_records=live,
          saved_records_pct=(total-live)*100/total,pages=pg[0],retained_pages=pg[j],saved_pages_pct=(pg[0]-pg[j])*100/pg[0])
    cases=read(guard(raw/'examples.json'))
    for x in cases:
        i=x['q'];j=int(np.where(final[i]==x['missing_id'])[0][0]);k=int(r[i,j])
        assert seed[i].tolist()==x['seed_ids'] and final[i].tolist()==x['ordered_ids']
        assert k>rule[x['mode']][1][i]
        same(x,tau=tau[i],first_rank=k,head_id=rank[i,k-1],head_squared_l2=d2[i,k-1],
             target_squared_l2=(o['final']>>32).astype('u4').view('f4')[i,j])
    print('PASS',len(summary),'summary rows,',len(pages_csv),'batch unions,',len(cases),'counterexamples')
if __name__=='__main__':verify(sys.argv[1])

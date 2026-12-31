"""T065. Cross-file check all entries in the experiment's five derived tables."""
from check_bills import *
def tables():
    sim=E/'results/sim-001/raw';gpu=E/'results/gpu-001/raw'
    out=E/'analysis'
    pair=rows(out/'paired.csv')
    primary=[v for v in pair if v['ref_run']=='confirm-001' and v['mode']==v['case']]
    assert rows(out/'primary.csv')==primary and len(primary)==10
    pkey=lambda r:(r['ref_run'],r['path'],r['case'],r['mode'])
    raw={pkey(r):r for r in rows(guard(sim/'grid.csv'))}
    assert len(raw)==len(pair)==len(set(map(pkey,pair)))==29
    for r in pair:
        a=raw[pkey(r)];base=raw[r['ref_run'],r['path'],'base','base']
        assert r['status']==a['status']
        for k in r.keys()-{'case','ref_run','path','mode','status'}:
            if k=='net_saved_excl_extra_us':
                v=sum(float(base[k])-float(a[k]) for k in ['tail_us','score_us','contention_us','wait_us'])
                assert abs(float(r[k])-v)<1e-4
                continue
            if k in a:v=float(a[k])
            else:
                key,suffix=k.rsplit('_',1)
                old=float(base[key]);new=float(a[key])
                v={'saved':old-new,'pct':100*(new-old)/old if old else 0.,'delta':new-old}[suffix]
            same(r,**{k:v})
    buckets=defaultdict(lambda:np.zeros(4,'i8'))
    cols=['pages','refs','unique_rows','lanes']
    for r in rows(V/'counts.csv'):
        for label in ('both',r['j']):
            buckets[r['case'],label]+=[int(r[x]) for x in cols]
    cuts=rows(out/'selectivity.csv')
    assert len(cuts)==len(buckets)==len(set((r['mode'],r['slab']) for r in cuts))==30
    for r in cuts:
        mode,slab=r['mode'],r['slab']
        assert int(r['online'])==int(mode in ['base','tri','tri_fb','pca','pca_fb'])
        for k,n,z in zip(cols,buckets[mode,slab],buckets['base',slab]):
            same(r,**{k:n,k+'_q':n/2048,k+'_saved_pct':(z-n)*100/z})
    threshold=rows(out/'thresholds.csv')
    oracle=np.load(V/'oracle.npz')
    assert [t['stage'] for t in threshold]==['routing','after_first','final_offline']
    for t,k in zip(threshold,['seed','first','final']):
        vals=unpack(oracle[k][:,9]).astype('f8')
        np.testing.assert_allclose([float(t[x]) for x in ['p10','p50','p90','maximum']],np.percentile(vals,[10,50,90,100]),rtol=0,atol=1e-7)
    _,times,_=inputs(gpu)
    bills=rows(guard(sim/'bills.csv'))
    group=rows(out/'gpu.csv')
    assert sorted((r['mode'],r['path']) for r in group)==sorted((r['mode'],r['path']) for r in primary)
    for r in group:
        mode,path=r['mode'],r['path']
        subset=[x for x in bills if pkey(x)==('confirm-001',path,mode,mode)]
        assert len(subset)==64
        for k in ['graph_delta','host_delta','pad','prep_delta','extra_ms']:
            same(r,**{'model_'+k+'_us':np.mean([float(z[k]) for z in subset])*2000})
        for k in ['graph','graph_wall','prep_wall','cold','hot','list','merge','release']:
            field={'graph':path+'_ms','graph_wall':path+'_wall','prep_wall':'prep_wall'}.get(k,k+'_ms')
            mean=lambda name:np.mean([times[i,j,name][field] for i in ix for j in (0,1)])*2e3
            before=mean('base');after=mean(mode)
            same(r,**{k+'_us':after,k+'_delta_us':after-before,k+'_pct':100*(after-before)/before})
    print('PASS derived tables: 29 paired rows, 10 primary, 30 selectivity, 3 threshold, 10 GPU costs')
if __name__=='__main__':tables()

"""T065. Reconstruct E023 absolute tariffs from the local GPU observations and E022."""
from ref import *
from collections import defaultdict
from statistics import median
R=67/14.56128
def same(record,**checks):
    for k,v in checks.items():
        assert np.isclose(float(record[k]),v,atol=2e-9,rtol=1e-12),(record,k,v)
def inputs(gpu):
    old={(r['ref_run'],r['path'],int(r['i']),int(r['j'])):r for r in rows(guard(PRE/'bills.csv')) if r['case']=='parallel_cold'}
    assert len(old)==256
    samples=defaultdict(list)
    counts={(int(r['i']),int(r['j']),r['case']):r for r in rows(V/'counts.csv')}
    seen=set()
    for r in rows(guard(gpu/'counts.csv')):
        tag=(int(r['i']),int(r['j']),r['mode'])
        assert tag not in seen
        seen.add(tag)
        c=counts[tag]
        for k,v in [('b','batch'),('pages','pages'),('records','refs'),('rows','unique_rows'),('span_rows','lanes'),('masks_sha','mask_sha'),('refs_sha','ref_sha')]:
            assert r[k]==c[v]
    assert len(seen)==320
    for r in rows(guard(gpu/'timing.csv')):
        i,j,mode=int(r['i']),int(r['j']),r['mode']
        assert r['records']==counts[i,j,mode]['refs']
        assert int(r['jobs'])==(1 if mode.endswith('_fb') else 2-2*j)
        assert int(r['b'])==int(counts[i,j,mode]['batch'])
        assert all(float(r[k])>0 for k in ['cold_ms','hot_ms','list_ms','merge_ms','release_ms'])
        samples[i,j,mode].append(r)
    assert set(samples)==seen
    obs={}
    for k,vals in samples.items():
        assert sorted(int(r['trial']) for r in vals)==list(range(7))
        assert len(set(r['tiles'] for r in vals))==1
        obs[k]={s:median(float(r[s]) for r in vals) for s in vals[0] if s.endswith(('_wall','_ms'))}
    return old,obs,counts
def capacity(mode,path):
    # 56 B per source row + archived (96,512) FP32 basis, or one FP16 pivot radius per posting.
    if mode=='base':return 0,0
    pca=mode.startswith('pca')
    static=(M*56+96*512*4) if pca else len(post)*2
    per_batch=64*35*4096*4+(1<<20)+int(path=='full')*2*CAP*4+int(pca)*64*96*4
    return static,2*per_batch
def price(gpu,raw):
    old,obs,counts=inputs(gpu)
    by=defaultdict(dict)
    for bill in rows(guard(raw/'bills.csv')):
        run,path,case,mode=[bill[k] for k in ('ref_run','path','case','mode')]
        b,i,j=[int(bill[k]) for k in ('b','i','j')]
        assert ix[b]==i and path in ('full','span') and case in (mode,'linear','no_fee','barrier')
        assert (i,j) not in by[run,path,case,mode]
        by[run,path,case,mode][i,j]=bill
        base=old[run,path,i,j]
        price=lambda k:float(base[k+'_ms'])
        x=obs[i,j,'base'];y=obs[i,j,mode];c=counts[i,j,mode]
        owner=int(c['refs'])
        assert c['batch']==str(b) and base['scored']==counts[i,j,'base']['refs']
        fees=case not in ('no_fee','linear')
        gate=mode.endswith('_fb')
        graph=y[path+'_ms']-x[path+'_ms']
        host=max(0,(y[path+'_wall']-y[path+'_ms'])-(x[path+'_wall']-x[path+'_ms']))
        prep=max(0,y['prep_wall']-x['prep_wall']) if fees else 0
        # Conservative extra 2 us per published slab. +1 us for reordering selected pivot distances.
        pad=0 if mode=='base' else .002*(1 if gate else 2-2*j)+(.001 if mode.startswith('tri') and not j else 0)
        ctrl=(graph/R+host+pad) if fees else 0.
        cold=y['cold_ms']/x['cold_ms'];hot=y['hot_ms']/x['hot_ms']
        free,busy=price('free'),price('busy');tail=0
        if case=='linear':
            free*=owner/int(base['scored']);busy*=owner/int(base['scored'])
        elif mode!='base':
            free=max(free*max(cold,hot),owner*1040/4.8e9)
            busy=max(free,owner*1040/1.8e9)
            # num_lists >=132 for every batch. Merge always launches 64 CTAs.
            assert trace[i,14]>=132
            def projected(t):
                clip=lambda ms,scale:min(ms,max(ms/scale,.001))
                return clip(t['list_ms'],R)+clip(t['merge_ms'],R*64/132)+t['release_ms']
            tail=projected(y)-projected(x)
        idx,work=capacity(mode,path)
        same(bill,gated=gate or case=='barrier',pages=int(c['pages']),scored=owner,rows=int(c['unique_rows']),
            lanes=int(c['lanes']) if path=='span' else 4*int(c['pages']),index_bytes=idx,workspace_bytes=work,
            graph_delta=graph,host_delta=host,pad=pad,prep_delta=prep,cold_ratio=cold,hot_ratio=hot,tail_delta=tail,
            extra_ms=ctrl+prep,front_ms=price('front')+(1-j)*ctrl,prep_ms=price('prep')+(1-j)*prep,
            feedback_ms=j*(ctrl+prep),free_ms=free,busy_ms=busy,cq_ms=price('cq'),tail_ms=price('tail')+tail)
    assert all(len(v)==64 for v in by.values())
    print('PASS raw GPU medians, 320 observation groups,',64*len(by),'slab tariffs')
    return by
if __name__=='__main__':price(*(E/'results'/r/'raw' for r in sys.argv[1:3]))

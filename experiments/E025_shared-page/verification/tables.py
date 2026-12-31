"""T073. Recompute the displayed comparisons from reconstructed counts, measured medians and checked grids."""
from common import *
from check_bills import raw_gpu, R
import sqlite3
def table(name,n):
    data=rows(E/'analysis'/name)
    assert len(data)==n
    return data
def check():
    z=np.load(V/'independent.npz')
    totals=z['stats'].sum((0,1))
    fields=['pages','rows','records','span_rows','query_pages','query_rows','shared_queries','shared_lists','overlap_pages','query_list_pages']
    q=z['per_query'];tau=z['tau']
    cohorts=['all','ordinary','zero']
    for name in ('selectivity.csv','traffic.csv'):
        seen=set()
        for r in table(name,6):
            k=modes.index(r['mode']);c=cohorts.index(r['cohort'])
            assert k in (2,3) and (k,c) not in seen
            seen.add((k,c))
            x,y=[dict(zip(fields,map(int,t))) for t in (totals[0,c],totals[k,c])]
            sel=[np.ones(2048,dtype='?'),tau>0,tau==0][c]
            n=int(sel.sum());a=x['pages'];b=y['pages'];u=x['query_pages'];j=x['query_list_pages'];d=192 if k==2 else 224
            if name=='selectivity.csv':
                delta=(q[:,0,:,0]-q[:,k,:,0]).ravel()[sel]
                same(r,queries=n,pages_before=a,pages_after=b,pages_saved=a-b,saved_pct=100*(a-b)/a,saved_q=(a-b)/n,
                     before_q=a/n,after_q=b/n,score_saved_q=(x['records']-y['records'])/n,
                     score_saved_pct=(x['records']-y['records'])/x['records']*100,logical_saved_q=delta.sum()/n,
                     logical_p50=np.quantile(delta,.5),logical_p95=np.quantile(delta,.95),logical_affected=np.count_nonzero(delta),
                     overlap_before=x['overlap_pages'],overlap_after=y['overlap_pages'])
            else:
                saved=x['span_rows']-y['span_rows']
                same(r,multi_query_pct=x['shared_queries']/a*100,multi_list_pct=x['shared_lists']/a*100,queries_per_page=u/a,
                     query_list_pages=j,query_pages=u,physical_pages=a,cross_list_tests_saved_pct=(j-u)/j*100,
                     cross_query_reads_saved_pct=(u-a)/u*100,density_pct=25*x['query_rows']/u,record_bytes=d,
                     synopsis_kib_q=a*d/(n*1024),span_saved_kib_q=saved/n,metadata_over_saved=a*d/(saved*1024),
                     bounds_executed=u*(1 if k==2 else 4),requested_pairs=x['query_rows'],score_refs=x['records'])
    for r in table('attribution.csv',2):
        k=modes.index(r['mode']);n,after,disable=totals[[0,k,k+2],0,0]
        same(r,total=n-after,ordinary_first=n-disable,zero_added=disable-after,zero_pct=100*(disable-after)/(n-after),
            total_q=(n-after)/2048,ordinary_q=(n-disable)/2048,zero_q=(disable-after)/2048,saved_pct=100*(n-after)/n)
    _,_,dev=raw_gpu(raw('gpu-001'))
    def series(f,m):return np.array([dev[b,0,m,f]['span_ms']*1000 for b in range(32)])
    for name,n in [('gpu.csv',4),('batches.csv',128)]:
        for r in table(name,n):
            f=r['family'];m=r['mode']
            x,y,w=(series(f,k) for k in ('base','owners',m))
            if n==4:
                op=np.mean
                same(r,added_p50_us=np.quantile(w-x,.5),added_p95_us=np.quantile(w-x,.95),
                     scaled_mask_us=(y-x).mean()/R,scaled_test_us=(w-y).mean()/R)
            else:op=lambda x:x[int(r['b'])]
            same(r,base_us=op(x),owners_us=op(y),tested_us=op(w),mask_path_us=op(y-x),test_delta_us=op(w-y),added_us=op(w-x))
    grid={key(r):r for r in rows(guard(raw('sim-001')/'grid.csv'))}
    for name,n in [('sweep.csv',6),('calibrations.csv',12)]:
        for r in table(name,n):
            run,m,case=key(r)
            assert m==case and (n==12 or run=='confirm-001')
            o=grid[run,'base','base'];v=grid[key(r)]
            assert all(r[k]==value for k,value in v.items())
            same(r,saved_q=float(o['pages_q'])-float(v['pages_q']),score_saved_q=float(o['scored_q'])-float(v['scored_q']),
                 net_cost_us=float(v['wall_us'])-float(o['wall_us']),
                 **{col+'_delta_pct':(float(v[col])-float(o[col]))/float(o[col])*100 for col in ('qps','useful_gbs','wire_gbs')})
            f=grid.get((run,m,'no_fee'),o if m=='base' else None)
            if f:
                same(r,no_fee_qps=float(f['qps']),no_fee_useful=float(f['useful_gbs']),
                     no_fee_saving_us=float(o['wall_us'])-float(f['wall_us']),exposed_fee_us=float(v['wall_us'])-float(f['wall_us']))
            else:assert all(r[k]=='' for k in ('no_fee_qps','no_fee_useful','no_fee_saving_us','exposed_fee_us'))
    print('PASS seven derived tables including both front ends and 128 paired observations',flush=True)
    p=guard(raw('profile-001')/'gpu.sqlite')
    db=sqlite3.connect(p.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
    assert db.execute('PRAGMA integrity_check').fetchone()==('ok',)
    archive={r['kernel']:r for r in table('kernels.csv',10)}
    for name,n in [('mask_rows',7),('tally_slots',36),('slot_prefix',36),('emit_live',36),('make_owners',18),('fold_owners',6),('filter_lists',18),('project96',12),('test_box',6),('test_fine',6)]:
        t=np.array([x[0] for x in db.execute('SELECT k.end-k.start FROM CUPTI_ACTIVITY_KIND_KERNEL AS k JOIN StringIds AS s ON s.id=k.shortName WHERE s.value=?',(name,))])/1e3
        assert len(t)==n and t.min()>0
        same(archive[name],calls=n,mean_us=t.mean(),median_us=np.median(t),min_us=t.min(),max_us=t.max())
        print('PASS Nsight kernel',name,n,'calls median us',np.median(t),'mean us',t.mean())
    db.close()
if __name__=='__main__':check()

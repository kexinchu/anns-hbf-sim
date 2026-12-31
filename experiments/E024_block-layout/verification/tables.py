"""T069. Audit published tables from raw reference counts, timings and service logs."""
from check_bills import *
from statistics import mean
D=E/'analysis'
def table(k):return rows(D/(k+'.csv'))
def selectivity(ref):
    c=rows(guard(ref/'counts.csv'))
    vals={(r['mode'],int(r['b'])):r for r in table('batches')}
    assert len(vals)==512
    a={r['mode']:r for r in table('selectivity')}
    assert len(a)==16
    groups=read(V/'layout.json')['groups']
    agg={}
    for m in modes:
        l,p=m.split('_')
        part=[r for r in c if (r['layout'],r['p'])==(l,p)]
        assert len(part)==64
        g={k:sum(int(x[k]) for x in part) for k in ('groups','rejected','pages','records','radial_pages','rows','span_rows','ideal_pages')}
        agg[m]=g
        saved=[sum(int(x['orig_pages'])-int(x['pages']) for x in part if int(x['b'])==b) for b in range(32)]
        for i,x in enumerate(saved):same(vals[m,i],pages_saved=x,pages_saved_q=x/64)
        pair=[x+y for x,y in zip(saved[:16],saved[16:])]
        o=agg['old_'+p]
        npg=31_143_678;nref=80_870_579
        assert (a[m]['layout'],a[m]['p'])==(l,p)
        same(a[m],groups_static=groups[l].get(p,0),groups_q=g['groups']/2048,groups_rejected_q=g['rejected']/2048,
           pages_q=g['pages']/2048,scored_q=g['records']/2048,pages_saved_q=(npg-g['pages'])/2048,
           pages_saved_pct=(npg-g['pages'])*100/npg,scores_saved_q=(nref-g['records'])/2048,
           scores_saved_pct=(nref-g['records'])*100/nref,saved_q_vs_old_same_p=(o['pages']-g['pages'])/2048,
           extra_band_saved_q=(g['radial_pages']-g['pages'])/2048,groups_delta_pct=(g['groups']-o['groups'])*100/max(1,o['groups']),
           actual_rows_q=g['rows']/2048,span_rows_q=g['span_rows']/2048,oracle_page_saving_pct=(npg-g['ideal_pages'])*100/npg,
           median_saved_q=median(saved)/64,biggest_batch_pair=pair.index(max(pair)) if p!='0' else -1,
           biggest_pair_share_pct=max(pair)*100/max(1,sum(saved)))
    print('PASS 16 reference selections and 512 batch contrasts',flush=True)
    return a
def check(ref,gpu=None,sim=None):
    a=selectivity(ref)
    if not gpu:return
    ts=raw_gpu(gpu)[-1]
    samples=table('gpu')
    assert len(samples)==16
    calibration={r['mode']:r for r in samples}
    for m in modes:
        l=m.split('_')[0]+'_0'
        for measure in ['span_ms','span_wall','prep_wall','cold_ms','hot_ms','list_ms','merge_ms','release_ms']:
            f=lambda mode:sum(ts[b,j,mode][measure] for b in range(32) for j in range(2))*1000/32
            k=measure.removesuffix('_ms')
            same(calibration[m],**{k+'_us':f(m),k+'_vs_old_us':f(m)-f('old_0'),k+'_vs_layout_us':f(m)-f(l)})
    print('PASS GPU timings and deltas',flush=True)
    if not sim:return
    grid={key(r):r for r in rows(guard(sim/'grid.csv'))}
    allrows=table('all');sweep=table('sweep')
    assert len(allrows)==len(grid)==46 and len(sweep)==16
    for r in allrows:
        run,m,case=key(r);row=grid[run,m,case];x=a[m];l=m.split('_')[0]+'_0'
        assert all(r[k]==v for k,v in row.items())
        for k,v in x.items():
            if k not in row:assert r[k]==v,(k,r[k],v)
        for tag,anchor in [('vs_old','old_0'),('vs_layout',l)]:
            base=grid[run,anchor,anchor]
            for k in ['qps','useful_gbs','wire_gbs']:same(r,**{k+'_'+tag+'_pct':100*(float(row[k])/float(base[k])-1)})
        for k in ['extra_us','score_us','tail_us','wait_us','contention_us','wall_us']:
            same(r,**{k+'_delta':float(row[k])-float(grid[run,'old_0','old_0'][k])})
    for r in sweep:
        m=r['mode'];l,p=m.split('_');layout=l+'_0'
        x=a[m];run='confirm-001'
        row=grid[run,m,m];free=grid[run,m,'no_fee' if p!='0' else m];alt=grid['main-001',m,m]
        anchor=grid[run,layout,layout];original=grid[run,'old_0','old_0']
        assert r['status']==row['status']
        for k in ('qps','mean_ms','p99_ms','pages_q','wire_gbs','useful_gbs','wait_us','vram_gib'):assert r[k]==row[k]
        same(r,p=int(p),save_q=float(x['pages_saved_q']),save_pct=float(x['pages_saved_pct']),scores_q=float(row['scored_q']),
             scores_saved_q=float(x['scores_saved_q']),groups_q=float(x['groups_q']),index_MiB=int(row['index_bytes'])/2**20,
             graph_delta_us=float(calibration[m]['span_vs_layout_us']),filter_us=float(row['extra_us'])-float(anchor['extra_us']),
             net_filter_us=float(row['wall_us'])-float(free['wall_us']),no_fee_qps=float(free['qps']),no_fee_gbs=float(free['useful_gbs']),
             qps_pct=100*(float(row['qps'])/float(original['qps'])-1),bw_pct=100*(float(row['useful_gbs'])/float(original['useful_gbs'])-1),
             alt_qps=float(alt['qps']),alt_gbs=float(alt['useful_gbs']))
    traffic=table('traffic')
    assert len(traffic)==14
    independent=read(V/'layout.json')['calls']
    for r in traffic:
        m=r['mode'];name,p=m.split('_')
        n=independent[name][p]
        looked=20*n+2*80_870_579
        wire=(69_260_084-2048*float(a[m]['span_rows_q']))*1024
        same(r,index_lookup_KiB_q=looked/(2048*1024),wire_saved_KiB_q=wire/(2048*1024),
            logical_lookup_to_saved_ratio=looked/wire,refs_per_decision=80_870_579/n)
    print('PASS all 14 logical traffic estimates')
    print('PASS 46 all.csv and 16 sweep.csv rows',flush=True)
if __name__=='__main__':check(*[raw(x) for x in sys.argv[1:]])

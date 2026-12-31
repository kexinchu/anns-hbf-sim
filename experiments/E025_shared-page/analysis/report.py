"""E025 tables. Preserve both mixed-batch marginal and cohort-only counts."""
from pathlib import Path
import csv,sys,json,statistics
import numpy as np
out=Path(__file__).resolve().parent
e=out.parent
def raw(name):
    p=e/'results'/name
    assert json.loads((p/'run.json').read_text())['status']=='completed'
    return p/'raw'
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def save(p,r):
    with (out/p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(r[0]));w.writeheader();w.writerows(r)
cfg=json.loads((e/'configs/grid.json').read_text())
ref=raw('ref-001')
d={(r['mode'],r['cohort']):{k:int(v) for k,v in r.items() if k not in ('cohort','mode')} for r in rows(ref/'totals.csv')}
queries=rows(ref/'queries.csv')
q={(r['mode'],int(r['q'])):r for r in queries}
assert len(q)==2048*6
sel=[];eff=[];split=[]
for m in ('box','fine'):
    for c in ('ordinary','zero','all'):
        a=d['base',c];b=d[m,c];n=a['queries'];delta=a['pages']-b['pages']
        assert b['pages']==d[m,'ordinary']['pages']+d[m,'zero']['pages']-b['overlap_pages'] if c=='all' else True
        ids=[i for i in range(2048) if c=='all' or q['base',i]['cohort']==c]
        logical=np.array([int(q['base',i]['query_pages'])-int(q[m,i]['query_pages']) for i in ids])
        assert len(ids)==n and logical.min()>=0 and logical.sum()==a['query_pages']-b['query_pages']
        sel.append(dict(mode=m,cohort=c,queries=n,pages_before=a['pages'],pages_after=b['pages'],pages_saved=delta,
            saved_pct=100*delta/a['pages'],saved_q=delta/n,before_q=a['pages']/n,after_q=b['pages']/n,
            score_saved_q=(a['records']-b['records'])/n,score_saved_pct=100*(1-b['records']/a['records']),
            logical_saved_q=logical.mean(),logical_p50=np.median(logical),logical_p95=np.percentile(logical,95),
            logical_affected=np.count_nonzero(logical),overlap_before=a['overlap_pages'],overlap_after=b['overlap_pages']))
        size=cfg['page_bytes'][m]
        meta=size*a['pages'];wire=1024*(a['span_rows']-b['span_rows'])
        eff.append(dict(mode=m,cohort=c,multi_query_pct=100*a['shared_queries']/a['pages'],
            multi_list_pct=100*a['shared_lists']/a['pages'],queries_per_page=a['query_pages']/a['pages'],
            query_list_pages=a['query_list_pages'],query_pages=a['query_pages'],physical_pages=a['pages'],
            cross_list_tests_saved_pct=100*(1-a['query_pages']/a['query_list_pages']),
            cross_query_reads_saved_pct=100*(1-a['pages']/a['query_pages']),
            density_pct=100*a['query_rows']/(4*a['query_pages']),record_bytes=size,
            synopsis_kib_q=meta/1024/n,span_saved_kib_q=wire/1024/n,metadata_over_saved=meta/wire,
            bounds_executed=a['query_pages']*(1 if m=='box' else 4),requested_pairs=a['query_rows'],score_refs=a['records']))
    a=d['base','all'];b=d[m,'all'];skip=d[m+'_normal','all']
    s=a['pages']-b['pages'];z=skip['pages']-b['pages'];u=a['pages']-skip['pages']
    assert s==u+z and d[m,'ordinary']=={**d[m+'_normal','ordinary'],'overlap_pages':d[m,'ordinary']['overlap_pages']}
    split.append(dict(mode=m,total=s,ordinary_first=u,zero_added=z,zero_pct=100*z/s,total_q=s/2048,
                      ordinary_q=u/2048,zero_q=z/2048,saved_pct=100*s/a['pages']))
save('selectivity.csv',sel);save('traffic.csv',eff);save('attribution.csv',split)
if '--selection' in sys.argv:sys.exit()
gpu=raw('gpu-001')
times={}
for r in rows(gpu/'timing.csv'):
    if int(r['j'])==0:times.setdefault((r['family'],r['mode'],int(r['b'])),[]).append(float(r['span_ms'])*1000)
assert len(times)==256 and all(len(x)==7 for x in times.values())
med={k:statistics.median(v) for k,v in times.items()}
price=cfg['tflops'][1]/cfg['tflops'][0]
control=[];batch=[]
for f in ('box','fine'):
    for m in (f,f+'_normal'):
        def series(m):return np.array([med[f,m,b] for b in range(32)])
        x,y,z=map(series,('base','owners',m))
        for b in range(32):
            batch.append(dict(family=f,mode=m,b=b,base_us=x[b],owners_us=y[b],tested_us=z[b],mask_path_us=y[b]-x[b],
                              test_delta_us=z[b]-y[b],added_us=z[b]-x[b]))
        control.append(dict(family=f,mode=m,base_us=x.mean(),owners_us=y.mean(),tested_us=z.mean(),mask_path_us=(y-x).mean(),
          test_delta_us=(z-y).mean(),added_us=(z-x).mean(),added_p50_us=np.median(z-x),added_p95_us=np.percentile(z-x,95),
          scaled_mask_us=(y-x).mean()/price,scaled_test_us=(z-y).mean()/price))
save('gpu.csv',control);save('batches.csv',batch)
sim=raw('sim-001');grid=rows(sim/'grid.csv')
assert len(grid)==17 and all(float(x['vram_gib'])<=7 and float(x['mean0'])<=10 and float(x['mean1'])<=10 and
      x['status']=='ok' and float(x['recall'])==9735/10240 for x in grid)
table={(r['ref_run'],r['mode'],r['case']):r for r in grid}
summ=[]
for run in ('confirm-001','main-001'):
    base=table[run,'base','base']
    for m in cfg['modes']:
        a=table[run,m,m];r=dict(a)
        for col in ('qps','useful_gbs','wire_gbs'):
            r[col+'_delta_pct']=100*(float(a[col])/float(base[col])-1)
        n=d[m,'all']
        assert n['pages']==round(float(a['pages_q'])*2048)
        assert n['records']==round(float(a['scored_q'])*2048)
        assert abs(float(a['useful_gbs'])-float(a['qps'])*n['rows']*.000001024/2048)<1e-6
        assert abs(float(a['wire_gbs'])-float(a['qps'])*n['span_rows']*.000001024/2048)<1e-6
        fee=table.get((run,m,'no_fee'),base if m=='base' else None)
        r.update(saved_q=float(base['pages_q'])-float(a['pages_q']),
            score_saved_q=float(base['scored_q'])-float(a['scored_q']),
            no_fee_qps=fee['qps'] if fee else '',no_fee_useful=fee['useful_gbs'] if fee else '',
            no_fee_saving_us=float(base['wall_us'])-float(fee['wall_us']) if fee else '',
            exposed_fee_us=float(a['wall_us'])-float(fee['wall_us']) if fee else '',
            net_cost_us=float(a['wall_us'])-float(base['wall_us']))
        summ.append(r)
save('sweep.csv',summ[:6]);save('calibrations.csv',summ)

"""Regenerate derived tables from immutable E023 runs. No GPU or simulator."""
from pathlib import Path
from statistics import median
from collections import defaultdict
import csv,sys,json
import numpy as np
out=Path(__file__).resolve().parent
e=out.parent
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def write(p,rows):
    with (out/p).open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
def source(name):
    r=e/'results'/name
    assert json.loads((r/'run.json').read_text())['status']=='completed'
    return r/'raw'
gpu=source('gpu-001')
sim=source(sys.argv[1] if len(sys.argv)>1 else 'sim-001')
modes=json.loads((e/'configs/grid.json').read_text())['modes']
grid=read(sim/'grid.csv')
def val(r,k):return float(r[k])
def pct(y,x):return (y/x-1)*100
rows=[];bills=read(sim/'bills.csv')
for r in grid:
    assert r['status']=='ok' and val(r,'recall')==9735/10240
    base,=[a for a in grid if a['ref_run']==r['ref_run'] and a['path']==r['path'] and a['case']=='base']
    def change(k):return val(r,k)-val(base,k)
    row=dict(ref_run=r['ref_run'],path=r['path'],mode=r['mode'],case=r['case'],status=r['status'])
    for k in ['qps','mean_ms','p99_ms','pages_q','scored_q','rows_q','useful_gbs','wire_gbs','equiv_gbs','vram_gib','recall']:
        row[k]=val(r,k)
    for k in ['qps','pages_q','scored_q','rows_q','useful_gbs','wire_gbs']:
        row[k+'_pct']=pct(val(r,k),val(base,k))
    for k in ['pages_q','scored_q','rows_q']:row[k+'_saved']=-change(k)
    for k in ['extra_us','feedback_us','score_us','tail_us','wait_us','contention_us','wall_us']:
        row[k+'_delta']=change(k)
    row['net_saved_excl_extra_us']=change('extra_us')-change('wall_us')
    assert abs(sum(change(k) for k in ['extra_us','score_us','tail_us','wait_us','contention_us'])-change('wall_us'))<1.e-4
    assert abs(row['useful_gbs']-row['rows_q']*row['qps']*1024/1e9)<1e-7
    rows.append(row)
    if r['ref_run']=='confirm-001' and r['path']=='span':
        print(r['mode'],r['case'],*(f'{row[k]:.3f}' for k in ('qps','qps_pct','mean_ms','p99_ms','useful_gbs','pages_q','scored_q','extra_us_delta','net_saved_excl_extra_us','wall_us_delta')))
assert len(rows)==29 and len(bills)==64*len(rows)
write('paired.csv',rows)
write('primary.csv',[r for r in rows if r['case']==r['mode'] and r['ref_run']=='confirm-001'])
ref=read(e/'verification/counts.csv')
summaries=[]
for case in dict.fromkeys(r['case'] for r in ref):
    for j in ['both','0','1']:
        def count(c):
            g=[r for r in ref if r['case']==c and (j=='both' or r['j']==j)]
            assert len(g)==(64 if j=='both' else 32)
            return {k:sum(int(r[k]) for r in g) for k in ('pages','refs','unique_rows','lanes')}
        a=count(case);b=count('base')
        r=dict(mode=case,slab=j,online=int(case in modes))
        for k in a:
            r[k]=a[k];r[k+'_q']=a[k]/2048;r[k+'_saved_pct']=-pct(a[k],b[k])
        if j=='both' and case in modes:
            for p in rows:
                if p['mode']==case:
                    assert all(p[l]==r[k+'_q'] for l,k in [('pages_q','pages'),('scored_q','refs'),('rows_q','unique_rows')])
        summaries.append(r)
write('selectivity.csv',summaries)
times=defaultdict(list)
for r in read(gpu/'timing.csv'):times[int(r['b']),r['mode'],int(r['j'])].append(r)
assert len(times)==320 and all(len(g)==7 for g in times.values())
def fee(m,path,k):
    return np.array([sum(median(float(x[k]) for x in times[b,m,j]) for j in [0,1])*1e3 for b in range(32)])
measure=[]
for path in ['span','full']:
    for m in modes:
        x=dict(path=path,mode=m)
        for key in [path+'_ms',path+'_wall','prep_wall','cold_ms','hot_ms','list_ms','merge_ms','release_ms']:
            a,b=fee(m,path,key),fee('base',path,key)
            field='graph' if key==path+'_ms' else ('graph_wall' if key==path+'_wall' else key.replace('_ms',''))
            x[field+'_us']=a.mean();x[field+'_delta_us']=(a-b).mean();x[field+'_pct']=pct(a.mean(),b.mean())
        segment=[r for r in bills if r['path']==path and r['case']==m and r['ref_run']=='confirm-001']
        for key in ['graph_delta','host_delta','pad','prep_delta','extra_ms']:
            x['model_'+key+'_us']=sum(val(r,key) for r in segment)*1e3/32
        assert abs(x['model_graph_delta_us']-x['graph_delta_us'])<1.e-6
        measure.append(x)
write('gpu.csv',measure)
keys=np.load(gpu/'trace.npz')['keys'][:,0]
thresholds=(keys[:,:,:,-1]>>32).astype('u4').view('f4').transpose(1,0,2).reshape(3,-1)
assert (np.diff(thresholds,axis=0)<=0).all()
write('thresholds.csv',[dict(stage=label,p10=np.percentile(v,10),p50=np.median(v),p90=np.percentile(v,90),maximum=v.max())
    for label,v in zip(['routing','after_first','final_offline'],thresholds)])
print('retained candidates and effective bytes verified. Two passes, each of 1024 queries.')

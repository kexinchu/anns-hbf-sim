"""Use run-level windows for QPS. Trial medians are per batch/segment, not pooled."""
from pathlib import Path
import csv,sys,json
from collections import defaultdict
import numpy as np
E=Path(__file__).resolve().parents[1]
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def write(name,rows):
    with (E/'analysis'/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def num(r):
    return {k:(v if k in ['case','key','ref_run','status','path','mode'] else float(v)) for k,v in r.items()}
def load(run,filename):
    d=E/'results'/run
    assert json.loads((d/'run.json').read_text())['status']=='completed'
    return [num(r) for r in read(d/'raw'/filename)]
def approx(a,b):assert abs(a-b)<1e-6,(a,b)
def pct(a,b):return 100*(a/b-1)
def get(rows,**fields):
    found,=[r for r in rows if all(r[k]==v for k,v in fields.items())]
    return found
def validate(r):
    approx(r['recall'],19470/20480);approx(r['pages_q'],31143678/2048)
    approx(r['qps']*34.004137/1000,r['useful_gbs'])
    approx(r['useful_gbs'],3072*r['active_pct']*r['active_util_pct']*r['payload_pct']/1e6)
    approx(r['qps']*r['wall_us']/1e6,64)
    approx(r['wall_us'],10+sum(r[k+'_us'] for k in parts))
    assert r['vram_gib']<7 and max(r['mean0'],r['mean1'])<10
    assert r['passed']==int(min(r['bw0'],r['bw1'])>1000)
    assert r['scored'] in (71473003,80870579)
parts=['front','prep','post','score','wait','contention']
gpu=[];complete=[];report=[];differences=[]
runs=['main-001','confirm-001','repeat-001','parallel-001']
if '--first' in sys.argv:runs=runs[:1]
for run in runs:
    rows=load(run,'grid.csv')
    if run!='parallel-001':
        d=load(run,'deltas.csv')
        for mode in sorted(set(r['mode'] for r in d)):
            for path in ['full','span']:
                block=[r for r in d if r['mode']==mode and r['path']==path]
                assert len(block)==64
                def us(k):return sum(x[k] for x in block)*1000/32
                def ss(k):return round(sum(x[k] for x in block))
                gpu.append(dict(run=run,mode=mode,path=path,
                    publish_us=us('graph')/2,publish_delta_us=us('graph_delta')/2,
                    prep_dev_us=us('prep_device')/2,prep_wall_us=us('prep_wall')/2,
                    cold_us=us('cold'),hot_us=us('hot'),cold_pct=0,hot_pct=0,
                    rows=ss('rows'),tiles=ss('tiles'),tile_pct=pct(ss('tiles'),ss('old_tiles'))))
    for r in rows:
        validate(r);c=get(rows,ref_run=r['ref_run'],case='control',path=r['path'])
        for k in ('wire_MB_q','useful_MB_q','pages_q'):approx(r[k],c[k])
        delta={k+'_delta_us':r[k+'_us']-c[k+'_us'] for k in parts}
        row=dict(run=run,**r,gain_pct=pct(r['qps'],c['qps']),gain_gbs=r['useful_gbs']-c['useful_gbs'],
                 delta_us=r['wall_us']-c['wall_us'],**delta)
        approx(row['delta_us'],sum(delta.values()));complete.append(row)
        if r['case'] in ('control','fused','head','parallel','parallel_cold','retain','linear'):
            report.append(row)
for r in gpu:
    b=get(gpu,run=r['run'],mode='base',path=r['path'])
    for k in ('hot','cold'):r[k+'_pct']=pct(r[k+'_us'],b[k+'_us'])
write('gpu.csv',gpu);write('sweep.csv',complete);write('paired.csv',report)
if len(runs)>1:
    assert len(complete)==18+28+8+20
    for r in complete:
        if r['case'] not in ('head','head_fixed_busy','head_roof','fused','fixed_busy','roof'):continue
        for ref in ('parallel','parallel_cold','parallel_wall','parallel_cold_wall'):
            b=get(report if ref in ('parallel','parallel_cold') else complete,run='parallel-001',
                  ref_run=r['ref_run'],case=ref,path=r['path'])
            differences.append(dict(run=r['run'],path=r['path'],ref_run=r['ref_run'],case=r['case'],
                   baseline=ref,base_qps=b['qps'],base_gbs=b['useful_gbs'],qps=r['qps'],gbs=r['useful_gbs'],
                   gain_pct=pct(r['qps'],b['qps']),delta_us=r['wall_us']-b['wall_us'],
                   gain_gbs=r['useful_gbs']-b['useful_gbs']))
    write('vs_parallel.csv',differences)
    print('vs parallel cold')
    for r in differences:
        if r['case'] in ('head','fused') and r['baseline']=='parallel_cold':
            print(r['run'],r['path'],r['case'],round(r['gain_pct'],3))
for r in complete:
    if r['case'] in ('control','fused','head','head_fixed_busy','head_roof','parallel_cold','parallel','retain','linear'):
        print(r['run'],r['ref_run'],r['key'],*[round(r[k],3) for k in ['qps','mean_ms','p99_ms','useful_gbs','gain_pct','delta_us','front_delta_us','prep_delta_us','score_delta_us','contention_delta_us','wait_delta_us']])
print('PASS',len(complete),'points',len(gpu),'CUDA comparisons')

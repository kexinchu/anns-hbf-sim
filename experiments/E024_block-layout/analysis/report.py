"""E024: summarize issued physical work, matched GPU measurements and elapsed times."""
from pathlib import Path
from collections import defaultdict
import csv,json,sys
import numpy as np
out=Path(__file__).resolve().parent
e=out.parent
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def save(p,rows):
    with (out/p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def raw(name):
    p=e/'results'/name
    assert json.loads((p/'run.json').read_text())['status']=='completed'
    return p/'raw'
def reduce_pct(new,old):return 100*(1-new/old)
cfg=json.loads((e/'configs/grid.json').read_text())
modes=cfg['modes']
ref=raw('ref-001')
nr=cfg['queries']
static=json.loads((raw('layout-001')/'groups.json').read_text())
counts=read(ref/'counts.csv')
summary={r['layout']+'_'+r['p']:{k:int(v) for k,v in r.items() if k!='layout'} for r in read(ref/'totals.csv')}
base=summary['old_0']
assert len(counts)==1024 and base['pages']==31143678 and base['records']==80870579
assert summary['new_0']==base
sel={};dist=[]
for m in modes:
    l,p=m.split('_');x=summary[m]
    parts=sorted((r for r in counts if (r['layout'],r['p'])==(l,p)),key=lambda r:(int(r['b']),int(r['j'])))
    assert all(v==sum(int(r[k]) for r in parts) for k,v in x.items() if k!='p')
    def values(k):return np.array([int(r[k]) for r in parts]).reshape(32,2).sum(1)
    saved=values('orig_pages')-values('pages')
    same_id=saved.reshape(2,16).sum(0)
    for j,a in enumerate(saved):
        dist.append(dict(mode=m,b=j,pages_saved=a,pages_saved_q=a/64))
    old=summary['old_'+p]
    sel[m]=dict(mode=m,layout=l,p=int(p),groups_static=static[l].get(p,0),groups_q=x['groups']/nr,
        groups_rejected_q=x['rejected']/nr,pages_q=x['pages']/nr,scored_q=x['records']/nr,
        pages_saved_q=saved.sum()/nr,pages_saved_pct=reduce_pct(x['pages'],base['pages']),
        scores_saved_q=(base['records']-x['records'])/nr,scores_saved_pct=reduce_pct(x['records'],base['records']),
        saved_q_vs_old_same_p=(old['pages']-x['pages'])/nr,extra_band_saved_q=(x['radial_pages']-x['pages'])/nr,
        groups_delta_pct=100*(x['groups']/old['groups']-1) if int(p) else 0.,
        actual_rows_q=x['rows']/nr,span_rows_q=x['span_rows']/nr,
        oracle_page_saving_pct=reduce_pct(x['ideal_pages'],base['pages']),
        median_saved_q=np.median(saved)/64,biggest_batch_pair=int(same_id.argmax()) if int(p) else -1,
        biggest_pair_share_pct=100*max(same_id)/saved.sum() if int(p) else 0.)
save('selectivity.csv',list(sel.values()));save('batches.csv',dist)
if '--selection' in sys.argv:sys.exit(0)
gpu=raw('gpu-001');t=defaultdict(list)
for r in read(gpu/'timing.csv'):
    t[r['mode'],int(r['b']),int(r['j'])].append(r)
assert len(t)==1024 and all(len(g)==7 for g in t.values())
def med(m,k):
    return np.array([sum(np.median([float(z[k]) for z in t[m,b,j]]) for j in [0,1]) for b in range(32)])*1000
device={}
for m in modes:
    anchor=m.split('_')[0]+'_0'
    r=dict(mode=m)
    for k in ['span_ms','span_wall','prep_wall','cold_ms','hot_ms','list_ms','merge_ms','release_ms']:
        v=med(m,k);a=med(anchor,k);base_v=med('old_0',k)
        key=k.replace('_ms','')
        r[key+'_us']=v.mean();r[key+'_vs_old_us']=(v-base_v).mean();r[key+'_vs_layout_us']=(v-a).mean()
    device[m]=r
save('gpu.csv',list(device.values()))
sim=raw(next((x for x in sys.argv[1:] if x.startswith('sim-')),'sim-001'))
grid=read(sim/'grid.csv')
d={(r['ref_run'],r['mode'],r['case']):r for r in grid}
assert len(d)==len(grid)==46
def table(run,m,case=None):return d[run,m,case or m]
def val(r,k):return float(r[k])
allrows=[]
for a in grid:
    m=a['mode'];run=a['ref_run'];l,p=m.split('_')
    c=table(run,'old_0');n=table(run,l+'_0')
    assert val(a,'recall')==9735/10240
    assert (a['status']=='ok')==(max(val(a,'mean0'),val(a,'mean1'))<=10 and val(a,'vram_gib')<=7)
    assert val(a,'pages_q')==sel[m]['pages_q'] and val(a,'scored_q')==sel[m]['scored_q']
    assert abs(val(a,'useful_gbs')-val(a,'qps')*val(a,'rows_q')*1024/1e9)<1e-7
    row={**sel[m],**a}
    for k in ['qps','useful_gbs','wire_gbs']:
        for tag,refrow in [('vs_old',c),('vs_layout',n)]:
            row[k+'_'+tag+'_pct']=-reduce_pct(val(a,k),val(refrow,k))
    for k in ['extra_us','score_us','tail_us','wait_us','contention_us','wall_us']:
        row[k+'_delta']=val(a,k)-val(c,k)
    assert abs(sum(row[k+'_delta'] for k in ['extra_us','score_us','tail_us','wait_us','contention_us'])-row['wall_us_delta'])<1.e-4
    allrows.append(row)
save('all.csv',allrows)
paired=[]
for m in modes:
    l,p=m.split('_');r,=[a for a in allrows if a['mode']==a['case']==m and a['ref_run']=='confirm-001']
    free=table('confirm-001',m,'no_fee' if p!='0' else m)
    anchor=table('confirm-001',l+'_0')
    prior=table('main-001',m)
    paired.append(dict(mode=m,p=int(p),status=r['status'],pages_q=r['pages_q'],save_q=r['pages_saved_q'],
        save_pct=r['pages_saved_pct'],scores_q=r['scored_q'],scores_saved_q=r['scores_saved_q'],
        groups_q=r['groups_q'],index_MiB=float(r['index_bytes'])/2**20,vram_gib=r['vram_gib'],
        graph_delta_us=device[m]['span_vs_layout_us'],filter_us=val(r,'extra_us')-val(anchor,'extra_us'),
        net_filter_us=val(r,'wall_us')-val(free,'wall_us'),no_fee_qps=free['qps'],no_fee_gbs=free['useful_gbs'],
        mean_ms=r['mean_ms'],p99_ms=r['p99_ms'],qps=r['qps'],qps_pct=r['qps_vs_old_pct'],
        useful_gbs=r['useful_gbs'],bw_pct=r['useful_gbs_vs_old_pct'],wire_gbs=r['wire_gbs'],wait_us=r['wait_us'],
        alt_qps=prior['qps'],alt_gbs=prior['useful_gbs']))
    print(m,*(f'{float(v):.3f}' for k,v in paired[-1].items() if k not in ('mode','status')))
save('sweep.csv',paired)
# Logical lookups for two large metadata arrays. Counts ignore cache reuse,
# transaction granularity, directory accesses and scratch writes.
traffic=[]
for m in modes:
    x=summary[m]
    if not x['p']:continue
    looked=x['groups']*20+2*base['records']
    spared=(base['span_rows']-x['span_rows'])*1024
    traffic.append(dict(mode=m,index_lookup_KiB_q=looked/nr/1024,wire_saved_KiB_q=spared/nr/1024,
        logical_lookup_to_saved_ratio=looked/spared,refs_per_decision=base['records']/x['groups']))
save('traffic.csv',traffic)

"""Pair at fixed B/W and page capacity; price each additional stage separately."""
from pathlib import Path
import csv,sys,math
e=Path(__file__).resolve().parents[1]
dst=e/'analysis'
def load(f):
    with f.open() as fp:
        return [{k:(v if k in ('group','status','mode','ref_key','kind','method','e016_status') or not v else int(v) if k in ('b','w','slots','mib') else float(v)) for k,v in r.items()} for r in csv.DictReader(fp)]
def write(name,rows):
    with (dst/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
ctrl=load(e/'results/control-001/raw/control.csv')
main=load(dst/'primary.csv')
old=load(e.parent/'E017_accelerator-scaling/analysis/primary.csv')
summary=[];cuts=[];window=[];cost=[]
def peak(vals):return max(vals,key=lambda r:(r['qps'],-r['pool_mib'],-r['mean_ms']))
def fmt(z):return f"{z:,.3f}"
for g,b in [('boundary',48),('geometric',64)]:
    admissible=[r for r in ctrl if r['group']==g and r['status']=='ok']
    best=peak(admissible)
    print(g,'best intact',best['b'],best['w'],best['pool_mib'],best['qps'])
    w2=[r for r in admissible if (r['b'],r['w'])==(b,2)]
    stream=[r for r in main if r['group']==g and r['b']==b and r['kind']=='stream']
    for w in (1,2,3,4,6):
        window.append(next(r for r in stream if r['w']==w and r['mib']==2048 and r['slots']==2))
    s=peak(r for r in stream if r['w']==2 and r['status']=='ok')
    paired=next(x for x in w2 if x['pool_mib']==s['pool_mib'])
    assert paired['qps']==peak(w2)['qps']
    saved=paired['idle_ms']-s['idle_ms']
    tax=s['contention_ms']-paired['contention_ms']
    net=saved-tax-s['overhead_ms']
    assert math.isclose(net,(paired['total_ms']-s['total_ms'])/s['batches'],abs_tol=1e-9)
    assert abs(s['overhead_ms']-sum(s[k] for k in ('prep_ms','list_ms','top_ms','release_ms','extra_core_ms')))<1e-8
    for rec in (s,paired):
        assert abs(rec['useful_gbs']*1e9/s['unique_q']/1024-rec['qps'])<1e-5
        assert abs(rec['wire_gbs']*1e9/s['pages_q']/4096-rec['qps'])<1e-5
    for role,r in [('whole_4gib',paired),('stream_4gib',s),('whole_tuned',best)]:
        summary.append(dict(variant=role,**{k:r[k] for k in ('group','b','w','pool_mib','vram_gib','qps','qps0','qps1','mean_ms','p99_ms','useful_gbs','wire_gbs','idle_ms','contention_ms','overhead_ms','stall_ms','media_ms')}))
    cost.append(dict(group=g,b=b,delta_pct=(s['qps']/paired['qps']-1)*100,
          p99_delta_pct=(s['p99_ms']/paired['p99_ms']-1)*100,removed_idle_us=saved*1000,
          added_contention_us=tax*1000,incremental_us=s['overhead_ms']*1000,net_saved_us=net*1000,
          prep_us=s['prep_ms']*1000,extra_core_us=s['extra_core_ms']*1000,
          list_us=s['list_ms']*1000,top_us=s['top_ms']*1000,release_us=s['release_ms']*1000))
    for row in load(dst/'by_chunk.csv'):
        if row['group']==g and row['b']==b:cuts.append(row)
write('paired.csv',summary);write('costs.csv',cost);write('windows.csv',window)
for c in cost:print(c)
a=[r for r in old if r['status']=='ok']
s=peak(r for r in main if r['status']=='ok' and r['kind']=='stream')
print('descriptive change across grids',*[100*(s[k]/max(r[k] for r in a)-1) for k in ('qps','useful_gbs')])
err=[]
for r in main:
    if r['kind']!='static':continue
    ref=[z for z in old if all(r[k]==z[k] for k in ('group','b','w')) and z['method']!='early']
    if ref:
        assert r['status']==ref[0]['status']
        err.append(abs(r['qps']/ref[0]['qps']-1))
print('reproduced',len(err),'E017 rows with max QPS relative error',max(err))
print('PASS')

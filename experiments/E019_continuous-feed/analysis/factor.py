"""Cross slot reservations and barriers without changing GPU accounting or grain."""
from pathlib import Path
import csv
e=Path(__file__).resolve().parents[1]
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
original=read(e.parent/'E018_streaming-slots/analysis/paired.csv')
ctrl=read(e/'results/factor-001/raw/grid.csv')
primary=read(e/'results/ordered-001/raw/grid.csv')
rows=[]
for B in ('48','64'):
    old=next(x for x in original if x['b']==B and x['variant']=='stream_4gib')
    base=next(x for x in primary if x['b']==B and x['pool_mib']=='4096' and x['grain_mib']=='2048')
    by={x['mode']:x for x in ctrl if x['b']==B}
    assert len(by)==4
    for k in ('qps','qps0','qps1','mean_ms','p99_ms','useful_gbs','wire_gbs'):
        assert abs(float(by['drain_reserve'][k])/float(old[k])-1)<2e-6
    for k in set(base)-{'mode','ref_key'}:assert base[k]==by['continuous_page'][k]
    for mode,x in by.items():
        drain=by['drain_'+mode.split('_')[1]]
        rows.append(dict(b=B,mode=mode,**{k:x[k] for k in (
            'qps','qps0','qps1','mean_ms','p99_ms','useful_gbs','wire_gbs','idle_us','contention_us','overhead_us')},
            vs_drained_pct=100*(float(x['qps'])/float(drain['qps'])-1),vs_old_pct=100*(float(x['qps'])/float(old['qps'])-1)))
with (e/'analysis/factor.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
print('endpoints match, 8 cases')

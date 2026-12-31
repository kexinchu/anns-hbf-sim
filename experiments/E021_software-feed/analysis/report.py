"""Check and summarize paired points without tuning on the confirmation round."""
from pathlib import Path
import csv,json
from math import isclose
import numpy as np
A=Path(__file__).resolve().parent;E=A.parent
def read(rid,name='grid.csv'):
    folder=E/'results'/(rid+'-001')
    assert json.loads((folder/'run.json').read_text())['status']=='completed'
    with (folder/'raw'/name).open() as f:
        return [{k:(v if k in ('key','route','path','status','case','run','charge') else float(v)) for k,v in r.items()} for r in csv.DictReader(f)]
def write(name,rows):
    with (A/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def lookup(data,key):
    row,=[r for r in data if r['key']==key]
    return row
def gain(x,y):return (x/y-1)*100
def verify(r):
    assert isclose(r['wall_us'],64e6/r['qps'])
    assert isclose(r['useful_gbs'],r['qps']*34.004137/1000)
    assert isclose(r['wire_gbs'],r['wire_MB_q']*r['qps']/1000)
    assert isclose(r['wall_us'],10+sum(r[k+'_us'] for k in ('front','prep','post','score','wait','contention')),abs_tol=.0001)
    assert isclose(r['useful_gbs'],3072*r['active_pct']*r['active_util_pct']*r['payload_pct']/1e6)
    assert isclose(100,r['dry_pct']+r['blocked_pct']+r['full_pct'])
    assert r['recall']==19470/20480
    assert bool(r['passed'])==(r['vram_gib']<=7 and max(r['mean0'],r['mean1'])<=10 and min(r['bw0'],r['bw1'])>1000)
allruns={k:read(k) for k in ('main','window','confirm','stress')}
assert [len(x) for x in allruns.values()]==[54,22,22,26]
rows=[];best=[]
for rid,data in allruns.items():
    prev=lookup(data,'old_full_2048_2_2_0_0')
    paired=lookup(data,'paired_full_2048_2_2_0_0')
    for r in data:
        verify(r)
        row=dict(run=rid,**r,gain_old=gain(r['qps'],prev['qps']),gain_matched=gain(r['qps'],paired['qps']),
                 saved_front=prev['front_us']-r['front_us'],saved_cycle=prev['wall_us']-r['wall_us'],
                 extra_wait=r['wait_us']-prev['wait_us'],extra_contention=r['contention_us']-prev['contention_us'],
                 useful_when_active=r['useful_gbs']*100/r['active_pct'])
        rows.append(row)
        if (rid in ('window','confirm') and r['grain_mib']==2048 and r['groups']==2 and r['route'] in ('paired','old','graph')):
            best.append(row)
    print(rid,'n',len(data),'fit',sum(r['status']=='ok' for r in data),'pass',sum(r['passed'] for r in data))
write('sweep.csv',rows);write('anchors.csv',best)
for r in best:
    if r['run']=='window':print(r['key'],*(round(r[k],3) for k in ['qps','mean_ms','p99_ms','useful_gbs','gain_old','gain_matched','saved_front','saved_cycle','extra_wait','extra_contention','useful_when_active']))
for path in ['full','span']:
    for rid in ['main','window','confirm']:
        top=max((r for r in allruns[rid] if r['route']=='graph' and r['status']=='ok' and r['path']==path),key=lambda r:r['qps'])
        assert top['passed'] and top['grain_mib']==2048 and top['groups']==2
        assert top['w']==(2 if rid=='main' else 3)
        for key in ('qps','bw0','bw1','mean_ms','vram_gib','p99_ms'):
            anchor=f'graph_{path}_2048_2_2_0_0'
            assert lookup(allruns['main'],anchor)[key]==lookup(allruns['window'],anchor)[key]
bank=read('bank-replay','bank.csv');live=read('online-replay','online.csv')
assert len(bank)==12 and len(live)==4
for r in bank:
    assert isclose(gain(r['qps'],r['original_qps']),r['gain_pct'])
    assert r['recall']==19470/20480 and r['vram_gib']<=7
    if r['charge']=='projected':assert r['gain_pct']<0
for r in live:
    assert isclose(r['qps']*r['distinct_MB_q']/1000,r['useful_gbs'])
    assert r['recall']==9743/10240 and r['same_ordered']==1003
    assert min(r['bw0'],r['bw1'])>1000
print('PASS 124 matched simulations, 12 bank alternatives, 4 live-route checks')

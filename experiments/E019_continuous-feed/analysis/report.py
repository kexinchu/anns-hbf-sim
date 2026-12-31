"""Produce paired comparisons from immutable run outputs. Refine is exploratory."""
from pathlib import Path
from collections import Counter
import csv,json
import numpy as np
E=Path(__file__).resolve().parents[1]; A=E/'analysis'
def raw(k):
    path=E/'results'/(k+'-001')
    assert json.loads((path/'run.json').read_text())['status']=='completed',k
    return path/'raw'
def read(path):
    with path.open() as f:
        return [{k:float(v) if k not in ('mode','ref_key','status','variant','group') else v for k,v in x.items()} for x in csv.DictReader(f)]
def write(k,rows):
    with (A/(k+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def best(rows):
    return max([r for r in rows if r['status']=='ok'],key=lambda r:(r['qps'],-r['pool_mib']))
batches=[48,64];modes=['ordered','matched','arrival']
pair=read(E.parent/'E018_streaming-slots/analysis/paired.csv')
base={int(r['b']):r for r in pair if r['variant']=='stream_4gib'}
whole={int(r['b']):r for r in pair if r['variant']=='whole_4gib'}
grid=[r for k in modes for r in read(raw(k)/'grid.csv')]
assert len(grid)==300 and len({r['ref_key'] for r in grid})==300
write('primary',grid)
for k in modes:print(k,Counter(r['status'] for r in grid if r['mode']==k))
roof=read(raw('roof')/'roof.csv')
def split(rows,b,k):
    return [x for x in rows if int(x['b'])==b and x['mode']==k]
def deltas(r):
    b=int(r['b']);old=base[b]
    v=dict(b=b,mode=r['mode'],grain_mib=r['grain_mib'],pool_mib=r['pool_mib'])
    for key in ['qps','mean_ms','p99_ms','useful_gbs','wire_gbs','overhead_us','idle_us','contention_us','dispatch_us','qps0','qps1','vram_gib']:
        v[key]=r[key]
    v.update(delta_pct=100*(r['qps']/old['qps']-1),vs_whole_pct=100*(r['qps']/whole[b]['qps']-1),
        pass0_pct=100*(r['qps0']/old['qps0']-1),pass1_pct=100*(r['qps1']/old['qps1']-1),
        saved_idle_us=old['idle_ms']*1000-r['idle_us'],added_contention_us=r['contention_us']-old['contention_ms']*1000,
        added_overhead_us=r['overhead_us']-old['overhead_ms']*1000,
        net_us=(1/old['qps']-1/r['qps'])*2048*1e6/r['batches'])
    assert abs(v['net_us']-v['saved_idle_us']+v['added_contention_us']+v['added_overhead_us'])<1e-4
    return v
winners=[];paired=[];grains=[];pools=[];ceilings=[]
for b in batches:
    for mode in modes:
        z=split(grid,b,mode)
        win=best(z);winners.append(win)
        paired.append(deltas(next(r for r in z if r['grain_mib']==2048 and r['pool_mib']==4096)))
        for m in sorted({r['grain_mib'] for r in z}):
            grains.append(best([r for r in z if r['grain_mib']==m]))
        for c in sorted({r['pool_mib'] for r in z if r['status']=='ok'}):
            pools.append(best([r for r in z if r['pool_mib']==c]))
        print(b,mode,*(round(win[k],3) for k in 'grain_mib pool_mib qps mean_ms p99_ms useful_gbs wire_gbs overhead_us idle_us contention_us'.split()))
    bws=[x for x in roof if x['b']==b]
    wire=sum(r['pages'] for r in bws)*4096/sum(r['ms'] for r in bws)/1e6
    fraction=win['useful_gbs']/win['wire_gbs']
    full=win['base_us']*win['batches']*.001
    speed=win['total_ms']/full
    ceilings.append(dict(b=b,byte_ratio=fraction,receive_wire=3000,receive_useful=3000*fraction,
        all_ready_wire=wire,all_ready_useful=wire*fraction,
        free_gpu_wire=win['wire_gbs']*speed,free_gpu_useful=win['useful_gbs']*speed,
        free_gpu_qps=win['qps']*speed,actual_wire=win['wire_gbs'],actual_useful=win['useful_gbs'],
        receive_pct=win['wire_gbs']/30,all_ready_pct=100*win['wire_gbs']/wire))
    assert abs(speed*win['useful_gbs']-next(x['no_media_no_extras_useful_gbs'] for x in read(E/'verification/gates.csv') if x['b']==b))<1e-6
write('winners',winners);write('ceilings',ceilings);write('same_pool',paired)
write('by_grain',grains);write('by_pool',pools)
write('deltas',[deltas(x) for x in winners])
sensitivity=read(raw('sensitivity')/'grid.csv')
assert len(sensitivity)==8
write('sensitivity',sensitivity)
fine=read(raw('refine')/'grid.csv')
assert len(fine)==108 and len({r['ref_key'] for r in fine+grid})==408
write('refined',[deltas(best(split(grid+fine,b,k))) for b in batches for k in modes])
audit=read(raw('audit')/'grid.csv')
for r in audit:
    target=next(x for x in winners if x['ref_key']==r['ref_key'])
    assert target==r
v=raw('verify')
m=read(v/'membership.csv')
z=np.load(v/'answers.npz')
data=np.load('build/tier30/spann/staged/p35.npz')['answers']
assert np.array_equal(data[:1024],data[1024:]) and int(z['peak'])<7*2**30
s=0;keys=set()
for B,b,rep,lo,i,g,ng,hits in z['cases']:
    assert np.array_equal(z['answers'][s:s+b],data[1024*rep+lo:1024*rep+lo+b])
    assert g==next(x['grain_mib'] for x in audit if x['b']==B)
    keys.add((B,i));s+=b
assert len(m)==76 and len(keys)==len(z['cases']) and keys=={(r['B'],r['row']) for r in m if r['rescored']}
assert all(r['rescored'] or r['reassigned']==0 for r in m)
print('Dynamic memberships',len(keys),'GPU checks',s,'queries')
for b in batches:print('reassigned',b,sum(r['reassigned'] for r in m if r['B']==b))

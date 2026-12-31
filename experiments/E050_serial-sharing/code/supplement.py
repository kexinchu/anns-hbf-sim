"""Sensitivity and metadata for the W=1 experiments, at the same frozen recall."""
from analyze import *
direct,_,_=ledger(['clock-direct-001'])
save(A/'direct_spann.csv',direct)
grid=read(A/'grid.csv')
best=read(A/'best.csv')
eligible=[x for x in grid if x['status']=='pass']
choices=[]
for level in ('L0','L1'):
    r=[x for x in eligible if x['level']==level and x['method']=='bang']
    ref=next(x for x in best if x['level']==level and x['method']=='spann')
    for limit in (0,1,2,4,6,8,10,12,14,16,18):
        candidates=[]
        for x in r:
            ms=float(x['mean_ms'])+limit*float(x['waves_weighted'])/1000
            q=1024e6/(1000*float(x['wall_ms'])+limit*float(x['waves']))
            if ms<=10:candidates.append((q,int(x['B']),ms))
        if not candidates:continue
        q,b,ms=max(candidates)
        choices.append(dict(level=level,extra_us_wave=limit,best_B=b,mean_ms=ms,qps=q,spann_qps=ref['qps'],faster=int(q>float(ref['qps']))))
save(A/'extra_time.csv',choices)
records=[]
for p in sorted((E/'results').glob('*/run.json')):
    z=load(p)
    records.append(dict(run=p.parent.name,status=z['status'],exit_code=z['exit_code'],resource=z['environment']['resource'],
                        start=z.get('started_at'),end=z.get('finished_at'),command=z['command']))
save(A/'runs.csv',records)
assert len(direct)==20 and len(grid)==146
for key in ['L0','L1']:
    assert max(float(x['qps']) for x in eligible if x['level']==key and x['method']=='bang')>max(float(x['qps']) for x in eligible if x['level']==key and x['method']=='spann')
print('diagnostics',len(records),'runs. SPANN alternative L0 peak:',max(x['qps'] for x in direct if x['status']=='pass'))

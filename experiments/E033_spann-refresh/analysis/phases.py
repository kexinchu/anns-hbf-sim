"""Count the initial-counter phases that meet each target independently."""
from collections import defaultdict
from report import save, read
groups = defaultdict(list)
for run in ('sweep-002','refine-001'):
    for case in read(run, 'cases.csv'):
        if case['case'] in ('paired','refine'):
            groups[int(case['us'])].append(case)
rows=[]
for us, samples in sorted(groups.items()):
    assert sorted(r['seed'] for r in samples)==list(range(3301,3309))
    assert all(r['X']==1000000 and r['die_groups']==64 and r['rate']==0 for r in samples)
    result=dict(us=us,phases=len(samples),qps_gt34000=sum(x['qps']>34000 for x in samples),
                mean_le10ms=sum(x['mean_ms']<=10 for x in samples),
                p99_le10ms=sum(x['p99_ms']<=10 for x in samples))
    for column in ('qps','mean_ms','p99_ms'):
        result[column+'_min']=min(x[column] for x in samples)
        result[column+'_max']=max(x[column] for x in samples)
    rows.append(result)
assert len(rows)==12
save('phases.csv',rows)

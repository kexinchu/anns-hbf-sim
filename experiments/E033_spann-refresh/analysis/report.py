"""Aggregate elapsed time, latency samples and die-write time, retaining phase extremes."""
from pathlib import Path
import csv,hashlib,json,sys
from collections import defaultdict
import numpy as np
E=Path(__file__).resolve().parents[1]
A=E/'analysis'
def read(run,name):
    d=E/'results'/run
    rec=json.loads((d/'run.json').read_text())
    assert rec['status']=='completed'
    f=d/'raw'/name
    assert hashlib.sha256(f.read_bytes()).hexdigest()==rec['raw_sha256'][str(f.relative_to(E.parents[1]))]
    with f.open() as fp:
        return [{k:(v if k=='case' else float(v)) for k,v in r.items()} for r in csv.DictReader(fp)]
def save(name,rows):
    with (A/name).open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def key(r):return tuple(r[k] for k in ['case','seed','X','us','rate','die_groups'])
def collect(run):
    events=defaultdict(list);batches=defaultdict(list)
    for r in read(run,'events.csv'):events[key(r)].append(r)
    for r in read(run,'batches.csv'):batches[key(r)].append(r)
    for r in read(run,'cases.csv'):
        tag=key(r);b=batches[tag];ev=events[tag]
        assert r['refreshes']==len(ev) and len(b)*64==r['queries']
        assert np.isclose(r['wall_ms'],b[-1]['finish_ms'])
        # Only time spent actually writing within foreground service, not drain or tail.
        t=r['wall_ms']*3e9
        r['die_ms']=sum(max(0,min(t,v['end_tick'])-v['start_tick']) for v in ev)/3e9
        r['multi']=sum(v['start_tick']-v['threshold_tick']>60000000 for v in ev)
        r['trigger_batches']=len({v['batch'] for v in ev})
        r['last_quarter_queue']=np.mean([j['queue_ms'] for j in b[-len(b)//4:]])
        r['first_quarter_queue']=np.mean([j['queue_ms'] for j in b[:len(b)//4]])
        r['lats']=np.repeat([v['lat_ms'] for v in b],64)
        assert abs(np.percentile(r['lats'],99)-r['p99_ms'])<1e-8
        yield r
def agg(cases):
    g=cases[0];avg=lambda k:float(np.mean([r[k] for r in cases]))
    samples=np.concatenate([r['lats'] for r in cases])
    q=sum(r['queries'] for r in cases);wall=sum(r['wall_ms'] for r in cases)
    assert len(samples)==q
    return dict(X=int(g['X']),us=int(g['us']),rate=int(g['rate']),domains=int(g['die_groups']),seeds=len(cases),queries=int(q),
              triggers=int(sum(r['refreshes'] for r in cases)),trigger_per_batch=avg('refreshes')*64/g['queries'],
              trigger_batch_pct=avg('trigger_batches')*6400/g['queries'],die_write_pct=100*avg('die_ms')/avg('wall_ms')/g['die_groups'],
              qps=1000*q/wall,qps_low=min(r['qps'] for r in cases),qps_high=max(r['qps'] for r in cases),
              mean_ms=samples.mean(),p50_ms=np.percentile(samples,50),p99_ms=np.percentile(samples,99),
              max_ms=samples.max(),gt10_pct=100*np.mean(samples>10),queue_ms=avg('queue_ms'),service_ms=avg('service_ms'),
              first_queue_ms=avg('first_quarter_queue'),last_queue_ms=avg('last_quarter_queue'),
              exposed_us=avg('wait_us'),hbm_us=avg('hbm_us'),cycle_us=wall*64000/q,
              multi_due=int(sum(r['multi'] for r in cases)))
def compare(rows,base):
    for r in rows:
        b=base[r['rate']]
        r.update(qps_change_pct=100*(r['qps']/b['qps']-1),delta_mean_ms=r['mean_ms']-b['mean_ms'],
                 delta_p99_ms=r['p99_ms']-b['p99_ms'],delta_cycle_us=r['cycle_us']-b['cycle_us'])
        if r['rate']==0:
            err=r['delta_cycle_us']-(r['exposed_us']-b['exposed_us'])-(r['hbm_us']-b['hbm_us'])
            assert abs(err)<1e-5,err
def group(rows):
    a=defaultdict(list)
    for r in rows:a[int(r['rate']),int(r['X']),int(r['us']),int(r['die_groups'])].append(r)
    return [agg(a[k]) for k in sorted(a)]
def main():
    off,cold,test=list(collect('check-001'))
    assert off['qps']==cold['qps'] and not cold['refreshes']
    sweep=list(collect('sweep-002'));iso=list(collect('isolate-001'))
    main=[r for r in sweep if r['case']=='paired'];assert len(sweep)==56 and len(main)==40 and len(iso)==16
    assert all(test[k]==main[1][k] for k in ('qps','mean_ms','p99_ms','refreshes'))
    refine=list(collect('refine-001'))
    assert len(refine)==56 and all(r['case']=='refine' for r in refine)
    closed=group([off]+main+refine)
    sensitivity=group([r for r in sweep if r['seed']<=3304 and r['us'] in [1000,52600]])
    controlled=group(iso+[r for r in main if r['seed']<=3304 and r['us'] in [1000,10000]])
    for n,table in [('closed',closed),('threshold',sensitivity),('scope',controlled)]:
        compare(table,{0:closed[0]});save(n+'.csv',table)
        for r in table:
            print(n,*[f'{r[k]:.4f}' for k in ['X','us','domains','triggers','qps','mean_ms','p99_ms','gt10_pct','qps_change_pct','die_write_pct','exposed_us']])
    assert len(closed)==13 and len(sensitivity)==6 and len(controlled)==6
    for a in [closed[1:],[r for r in controlled if r['us']==1000],[r for r in controlled if r['us']==10000]]:
        assert len({r['triggers'] for r in a})==1
    if '--closed' in sys.argv:return
    op=group(list(collect('open-001')));assert len(op)==12
    compare(op,{r['rate']:r for r in op if r['X']==0})
    save('open.csv',op)
    for r in op:print('open',*[f'{r[k]:.3f}' for k in ['rate','us','qps','mean_ms','p99_ms','queue_ms','first_queue_ms','last_queue_ms','gt10_pct']])
if __name__=='__main__':main()

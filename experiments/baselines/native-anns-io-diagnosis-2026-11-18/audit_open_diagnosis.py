"""Independent remote CPU-only open-arrival audit for diagnostic suites."""
import argparse,json,socket
from pathlib import Path
import numpy as np
assert socket.gethostname()=='kexin-server'
ap=argparse.ArgumentParser();ap.add_argument('--prefix',required=True);a=ap.parse_args();r=Path(__file__).resolve().parent
load=lambda p:json.loads(p.read_text())
s=load(r/(a.prefix+'_summary.json'));plan=load(r/(a.prefix+'_plan.json'));assert s['complete'];assert len(s['results'])==len(plan['cases'])
out=[]
for compact,case in zip(s['results'],plan['cases']):
 tag=compact['tag'];j=load(r/tag/'results.json');sc=load(r/tag/'arrival_schedule.json');assert j['complete'];w=j['window'];rows=j['rows'];assert w['kind']=='open_loop';duration=(w['end_ns']-w['start_ns'])/1e9;assert duration==plan['args']['duration'];assert w['rate']==case['rate'] and w['seed']==case['seed']
 rng=np.random.default_rng(case['seed']);times=[];t=0.
 while True:
  t+=float(rng.exponential(1/case['rate']))
  if t>=duration:break
  times.append(t)
 order=rng.permutation(np.arange(case['start'],case['start']+case['count']));expected=[dict(rid=i,qid=int(order[i%len(order)]),arrival_ns=w['start_ns']+int(t*1e9)) for i,t in enumerate(times)]
 assert expected==sc['arrivals'];assert len(rows)==len(expected)==j['requests']==w['total'];assert [x['rid'] for x in rows]==list(range(len(rows)));assert all(x['success'] for x in rows)
 assert all({k:x[k] for k in ('rid','qid','arrival_ns')}==ex for x,ex in zip(rows,expected))
 for b in w['backlog']:
  arrived=sum(x['arrival_ns']<=b['time_ns'] for x in rows);done=sum(x['done_ns']<=b['time_ns'] for x in rows);admit=sum(x['admit_ns']<=b['time_ns'] for x in rows)
  assert (arrived,done,admit-done,arrived-admit)==(b['arrived'],b['completed'],b['active'],b['external_pending']),(tag,b)
 lat=np.array([(x['done_ns']-x['arrival_ns'])/1e6 for x in rows]);admission=np.array([(x['admit_ns']-x['arrival_ns'])/1e6 for x in rows]);io=np.array([(x['io_return_ns']-x['io_thread_start_ns'])/1e6 for x in rows])
 for stat,val in [('mean',lat.mean()),('p50',np.median(lat)),('p95',np.quantile(lat,.95)),('p99',np.quantile(lat,.99))]:assert abs(j['latency_ms'][stat]-val)<1e-6
 completed=sum(w['start_ns']<=x['done_ns']<w['end_ns'] for x in rows);assert completed==j['completed_in_window'];assert abs(j['window_qps']-completed/duration)<1e-9;assert abs(j['drained_qps']-len(rows)/((max(x['done_ns'] for x in rows)-w['start_ns'])/1e9))<1e-9
 out.append(dict(tag=tag,rate=case['rate'],seed=case['seed'],arrival_seconds=duration,arrivals=len(rows),completed_in_window=completed,backlog_at_window_end=len(rows)-completed,window_qps=j['window_qps'],drained_qps=j['drained_qps'],drain_after_window_s=(w['drain_end_ns']-w['end_ns'])/1e9,latency_ms=j['latency_ms'],admission_mean_ms=float(admission.mean()),admission_p99_ms=float(np.quantile(admission,.99)),io_mean_ms=float(io.mean()),io_p99_ms=float(np.quantile(io,.99)),all_schedule_backlog_latency_checks_pass=True))
result=dict(complete=True,prefix=a.prefix,cases=len(out),rows=out,scope='Poisson schedule regenerated exactly, including stopping draw before query permutation. Every generated arrival returned; all latency includes drain and all queue samples recomputed. Completeness is not steady capacity. Pair equal seeds/rates/windows before causal backend comparisons; retain device slow states.')
(r/(a.prefix+'_open_independent_audit.json')).write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

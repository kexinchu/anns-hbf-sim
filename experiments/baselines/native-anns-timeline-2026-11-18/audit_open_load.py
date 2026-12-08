"""Independent CPU-only schedule/statistics/telemetry audit; run remotely only."""
import argparse,datetime,json,re,socket
from pathlib import Path
import numpy as np
assert socket.gethostname()=='kexin-server'
ap=argparse.ArgumentParser();ap.add_argument('--prefix',default='load8_v1');ap.add_argument('--allow-incomplete-suite',action='store_true');a=ap.parse_args()
root=Path(__file__).resolve().parent
plan=json.loads((root/(a.prefix+'_plan.json')).read_text())
if not a.allow_incomplete_suite: assert json.loads((root/(a.prefix+'_summary.json')).read_text())['complete']
def utc(s,fmt):return datetime.datetime.strptime(s,fmt).replace(tzinfo=datetime.timezone.utc).timestamp()
samples=[];timestamp=None;headers=None;block=0
for line in (root/(a.prefix+'.iostat')).read_text().splitlines():
 if re.fullmatch(r'\d\d/\d\d/\d\d \d\d:\d\d:\d\d',line.strip()):timestamp=utc(line.strip(),'%m/%d/%y %H:%M:%S');block+=1
 elif line.startswith('Device'): headers=line.split()[1:]
 elif line.startswith(('nvme0n1 ','nvme1n1 ')) and block>1:
  cols=line.split();samples.append(dict(time=timestamp,device=cols[0],**dict(zip(headers,map(float,cols[1:])))))
gpu=[]
for line in (root/(a.prefix+'.gpu')).read_text().splitlines()[1:]:
 cols=[x.strip() for x in line.split(',')]
 if len(cols)==6:gpu.append(dict(time=utc(cols[0],'%Y/%m/%d %H:%M:%S.%f'),util=float(cols[1].split()[0]),memutil=float(cols[2].split()[0])))
def telemetry(start,end):
 d={}
 for dev in ('nvme0n1','nvme1n1'):
  ss=[x for x in samples if x['device']==dev and start+1<=x['time']<=end]
  d[dev]={'samples':len(ss)}
  if ss:
   d[dev].update({k+'_mean':float(np.mean([x[k] for x in ss])) for k in ('rkB/s','r_await','aqu-sz','%util')})
   d[dev]['r_await_max']=max(x['r_await'] for x in ss)
   d[dev]['r_await_read_weighted']=sum(x['r_await']*x['r/s'] for x in ss)/max(1,sum(x['r/s'] for x in ss))
 gs=[x for x in gpu if start<=x['time']<end]
 d['gpu']={'samples':len(gs),'util_mean':float(np.mean([x['util'] for x in gs])) if gs else None,'util_max':max((x['util'] for x in gs),default=None)}
 return d
out=[]
quality=json.loads((root/'quality8_v1_quality/results.json').read_text())
identity_keys=('candidate_position_sha256','page_key_sha256','output_ids','output_distances')
quality_identity={x['qid']:tuple(x[k] for k in identity_keys) for x in quality['rows']}
stage_pairs=dict(admission=('arrival_ns','admit_ns'),producer_queue=('admit_ns','producer_start_ns'),route=('producer_start_ns','route_done_ns'),producer=('route_done_ns','candidate_ready_ns'),export=('candidate_ready_ns','candidate_export_done_ns'),descriptor=('candidate_export_done_ns','descriptor_done_ns'),submit_bridge=('descriptor_done_ns','io_submit_ns'),io_wait=('io_submit_ns','io_thread_start_ns'),io=('io_thread_start_ns','io_return_ns'),gather=('io_return_ns','gather_done_ns'),consumer_queue=('consumer_enqueue_ns','consumer_start_ns'),consumer=('consumer_start_ns','done_ns'))
for case in plan['cases']:
 tag=a.prefix+'_'+case['name'];p=root/tag/'results.json'
 if not p.exists():
  assert a.allow_incomplete_suite;continue
 j=json.loads(p.read_text());assert j['complete'];w=j['window'];rows=j['rows'];s=json.loads((root/tag/'arrival_schedule.json').read_text())
 duration=(w['end_ns']-w['start_ns'])/1e9;rng=np.random.default_rng(case['seed']);t=0.;times=[]
 while True:
  t+=float(rng.exponential(1/case['rate']))
  if t>=duration:break
  times.append(t)
 order=rng.permutation(np.arange(case['start'],case['start']+case['count']))
 expected=[dict(rid=i,qid=int(order[i%len(order)]),arrival_ns=w['start_ns']+int(t*1e9)) for i,t in enumerate(times)]
 assert expected==s['arrivals'];assert len(rows)==len(expected)==w['total']==j['requests'];assert [x['rid'] for x in rows]==list(range(len(rows)))
 assert all({k:x[k] for k in ('rid','qid','arrival_ns')}==e for x,e in zip(rows,expected));assert all(x['success'] for x in rows)
 assert all(tuple(x[k] for k in identity_keys)==quality_identity[x['qid']] for x in rows)
 for name,(ka,kb) in stage_pairs.items():
  values=np.array([(x[kb]-x[ka])/1e6 for x in rows])
  for stat,val in [('mean_ms',values.mean()),('p50_ms',np.median(values)),('p99_ms',np.quantile(values,.99))]:assert abs(j['stages'][name][stat]-val)<1e-7
 lat=np.array([(x['done_ns']-x['arrival_ns'])/1e6 for x in rows])
 for k,v in [('mean',lat.mean()),('p50',np.median(lat)),('p95',np.quantile(lat,.95)),('p99',np.quantile(lat,.99))]: assert abs(j['latency_ms'][k]-v)<1e-7
 assert abs(j['fraction_recall_ge_09']-np.mean([x['hits']>=9 for x in rows]))<1e-12
 completed=sum(x['done_ns']<w['end_ns'] for x in rows);assert completed==j['completed_in_window'];assert abs(j['window_qps']-completed/duration)<1e-10
 for b in w['backlog']:
  n=sum(x['arrival_ns']<=b['time_ns'] for x in rows);c=sum(x['done_ns']<=b['time_ns'] for x in rows);ad=sum(x['admit_ns']<=b['time_ns'] for x in rows)
  assert (n,c,ad-c,n-ad)==(b['arrived'],b['completed'],b['active'],b['external_pending']),(tag,b)
 anchor=s['clock_anchor'];offset=(anchor['wall_ns']-anchor['monotonic_ns'])/1e9
 start=w['start_ns']/1e9+offset;end=w['end_ns']/1e9+offset
 bins=[]
 for bstart in np.arange(0,(w['drain_end_ns']-w['start_ns'])/1e9,10):
  lo=w['start_ns']+int(bstart*1e9);hi=lo+10_000_000_000
  rr=[x for x in rows if lo<=x['done_ns']<hi]
  bins.append(dict(start_s=float(bstart),completions=len(rr),max_io_ms=max(((x['io_return_ns']-x['io_thread_start_ns'])/1e6 for x in rr),default=0),telemetry=telemetry(start+bstart,start+bstart+10)))
 out.append(dict(tag=tag,all_schedule_and_queue_checks_pass=True,requests=len(rows),completed_in_window=completed,backlog_at_window_end=len(rows)-completed,window_qps=j['window_qps'],drained_qps=j['drained_qps'],drain_after_window_s=(w['drain_end_ns']-w['end_ns'])/1e9,latency_ms=j['latency_ms'],stages=j['stages'],cuda_mean_ms=j['cuda_mean_ms'],window_utc=datetime.datetime.fromtimestamp(start,datetime.timezone.utc).isoformat(),telemetry=telemetry(start,end),bins=bins))
result=dict(complete=not a.allow_incomplete_suite,cases=len(out),rows=out,telemetry_scope='UTC aligned using per-case monotonic/wall anchor; first iostat since-boot block excluded; only full 1s iostat intervals within window. GPU samples point filtered. OS whole-device telemetry, not per-process attribution or physical peak. r_await_mean is mean of reported interval means; read-weighted mean also supplied.')
(root/(a.prefix+'_open_independent_audit.json')).write_text(json.dumps(result,indent=2))
for x in out:print(json.dumps({k:v for k,v in x.items() if k not in ('bins','stages')}))

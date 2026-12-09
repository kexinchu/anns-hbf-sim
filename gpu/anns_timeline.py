"""Unified research timeline. Service work is NOT summed into hardware latency.
Explicit normalized single-CTA service sharing, not an inferred bandwidth model.
Physical memory credit count remains unknown. No inter-CTA cache prediction.
"""
import math
from collections import defaultdict
KINDS={'launch_residual','compute','payload_inclusive'}
def simulate(jobs,*,resident_ctas,sharing):
 if type(resident_ctas)!=int or resident_ctas<1:raise ValueError('explicit CTA admission scenario required')
 if sharing not in ('processor_sharing','ideal_overlap'):raise ValueError('explicit sharing scenario required')
 ids=set();work=defaultdict(float)
 for j in jobs:
  if type(j['id'])!=int or j['id'] in ids:raise ValueError('duplicate/invalid CTA')
  ids.add(j['id'])
  if type(j['sm'])!=int or j['sm']<0 or not math.isfinite(j['arrival_ns']) or j['arrival_ns']<0:raise ValueError('SM/arrival')
  keys=set()
  if not j['stages']:raise ValueError('empty job')
  for s in j['stages']:
   if s['id'] in keys or s['kind'] not in KINDS:raise ValueError('duplicate/unknown charge')
   keys.add(s['id'])
   if not math.isfinite(s['service_ns']) or s['service_ns']<0:raise ValueError('invalid service')
   work[s['kind']]+=s['service_ns']
 original_jobs=jobs;prepared=[];prefix=[]
 for j in jobs:
  launch=[s for s in j['stages'] if s['kind']=='launch_residual']
  if launch:
   if len(launch)!=1 or j['stages'][0] is not launch[0] or len(j['stages'])==1:raise ValueError('launch residual must be a single prefix')
   s=launch[0];end=j['arrival_ns']+s['service_ns']
   prefix.append(dict(cta=j['id'],sm=None,stage=s['id'],kind=s['kind'],service_ns=s['service_ns'],start_ns=j['arrival_ns'],end_ns=end))
   prepared.append(dict(j,arrival_ns=end,stages=j['stages'][1:]))
  else:prepared.append(j)
 jobs=prepared
 future=sorted(jobs,key=lambda j:(j['arrival_ns'],j['id']));waiting=[];active={};admitted=defaultdict(int);logs=prefix;done={};now=0.;admission={}
 def enter(j,index):
  s=j['stages'][index];active[j['id']]=dict(job=j,index=index,remaining=float(s['service_ns']),start=now)
 while future or waiting or active:
  while future and future[0]['arrival_ns']<=now:waiting.append(future.pop(0))
  for j in list(waiting):
   if admitted[j['sm']]<resident_ctas:
    waiting.remove(j);admitted[j['sm']]+=1;admission[j['id']]=now;enter(j,0)
  # Complete zero work and simultaneous stages before advancing time.
  finished=[v for v in active.values() if v['remaining']<=0]
  if finished:
   for v in sorted(finished,key=lambda v:v['job']['id']):
    j=v['job'];s=j['stages'][v['index']];del active[j['id']]
    logs.append(dict(cta=j['id'],sm=j['sm'],stage=s['id'],kind=s['kind'],service_ns=s['service_ns'],start_ns=v['start'],end_ns=now))
    if v['index']+1<len(j['stages']):enter(j,v['index']+1)
    else:done[j['id']]=now;admitted[j['sm']]-=1
   continue
  counts=defaultdict(int)
  for v in active.values():counts[v['job']['sm']]+=1
  rates={i:(1/counts[v['job']['sm']] if sharing=='processor_sharing' else 1.) for i,v in active.items()}
  finish=min((now+v['remaining']/rates[i] for i,v in active.items()),default=math.inf)
  arrival=future[0]['arrival_ns'] if future else math.inf;next_time=min(finish,arrival)
  if not math.isfinite(next_time):raise RuntimeError('deadlock')
  dt=next_time-now
  for i,v in active.items():v['remaining']=0. if now+v['remaining']/rates[i]<=next_time else v['remaining']-dt*rates[i]
  now=next_time
 total=sum(work.values());charged=sum(x['service_ns'] for x in logs)
 if not math.isclose(total,charged,rel_tol=1e-9,abs_tol=1e-6):raise AssertionError('service not conserved')
 return dict(schema='anns-timeline-v1',scenario=sharing,resident_ctas_per_sm=resident_ctas,physical_outstanding_sector_capacity=None,hardware_accepted=False,cache_interference_predicted=False,makespan_ns=max(done.values(),default=0.),service_work_ns=dict(work),events=logs,queries=[dict(id=j['id'],arrival_ns=j['arrival_ns'],admission_ns=admission[j['id']],finish_ns=done[j['id']],response_ns=done[j['id']]-j['arrival_ns']) for j in original_jobs])

"""Address-driven ANNS execution. Cache/service state shared during execution.
C3 effective service parameters retained, not raw hardware timings. Physical
sector-credit capacity and shared-L2 bandwidth are UNKNOWN, not invented limits.
"""
import heapq,math
from collections import defaultdict,Counter
from payload_model import Cache
class LiveEngine:
 def __init__(self,cfg):self.cfg=cfg;self.l1={};self.l2=Cache(cfg.l2_bytes)
 def run(self,jobs,*,resident_ctas_per_sm=1,policy='ca',record_events=False):
  if type(resident_ctas_per_sm)!=int or resident_ctas_per_sm<1 or policy not in ('ca','cg'):raise ValueError('explicit admission/policy required')
  identifiers=set()
  for j in jobs:
   if j['id'] in identifiers or type(j['sm'])!=int or j['sm']<0:raise ValueError('CTA identity/mapping')
   identifiers.add(j['id']);keys=set()
   if not j['stages'] or not math.isfinite(j['arrival_ns']) or j['arrival_ns']<0:raise ValueError('invalid job')
   for i,s in enumerate(j['stages']):
    if s['id'] in keys:raise ValueError('duplicate charge')
    keys.add(s['id'])
    if s['kind']=='payload':
     if 'service_ns' in s:raise ValueError('payload must be addressed, not pre-timed')
     if not s['streams'] or len(s['streams'])>128:raise ValueError('invalid streams')
     for stream in s['streams']:
      for tx in stream:
       if not tx or len(tx)!=len(set(tx)) or any(type(x)!=int or x<0 for x in tx):raise ValueError('invalid sectors')
    elif s['kind'] in ('compute','launch_residual'):
     if not math.isfinite(s['service_ns']) or s['service_ns']<0:raise ValueError('invalid duration')
     if s['kind']=='launch_residual' and i!=0:raise ValueError('launch must be prefix')
    else:raise ValueError('unknown/double cost')
  c=self.cfg;self.l1={sm:Cache(c.l1_bytes if policy=='ca' else 0) for sm in {j['sm'] for j in jobs}}
  events=[];serial=0;now=0.;pending={};issue=defaultdict(float);compute=defaultdict(float);occupied=Counter();waiting=defaultdict(list);state={};stats=Counter();log=[];finished={};stages=[]
  def push(t,priority,kind,data):
   nonlocal serial
   serial+=1;heapq.heappush(events,(t,priority,serial,kind,data))
  def admit(sm):
   while waiting[sm] and occupied[sm]<resident_ctas_per_sm:
    j=waiting[sm].pop(0);occupied[sm]+=1;state[j['id']]=dict(job=j,index=(1 if j['stages'][0]['kind']=='launch_residual' else 0),admission=now);push(now,2,'stage',j['id'])
  for j in jobs:
   launch=j['stages'][0]['service_ns'] if j['stages'][0]['kind']=='launch_residual' else 0
   if launch:stages.append(dict(cta=j['id'],kind='launch_residual',start_ns=j['arrival_ns'],end_ns=j['arrival_ns']+launch,service_ns=launch))
   push(j['arrival_ns']+launch,2,'arrive',j)
  while events:
   now,_,_,kind,data=heapq.heappop(events)
   if kind=='arrive':waiting[data['sm']].append(data);admit(data['sm']);continue
   if kind=='stage':
    v=state[data];j=v['job'];i=v['index']
    if i==len(j['stages']):finished[data]=now;occupied[j['sm']]-=1;admit(j['sm']);continue
    s=j['stages'][i];v['start']=now
    if s['kind']=='compute':
     start=max(now,compute[j['sm']]);compute[j['sm']]=start+s['service_ns'];stats['compute_service_ns']+=s['service_ns'];stats['compute_queue_ns']+=start-now;push(compute[j['sm']],1,'advance',data)
    else:
     v['left']=sum(bool(x) for x in s['streams']);v['end']=now
     if not v['left']:push(now+c.barrier_ns,1,'advance',data)
     for w,stream in enumerate(s['streams']):
      if stream:push(now,3,'issue',(data,w,0))
    continue
   if kind=='advance':
    v=state[data];s=v['job']['stages'][v['index']];stages.append(dict(cta=data,stage=s['id'],kind=s['kind'],start_ns=v['start'],end_ns=now));v['index']+=1;push(now,2,'stage',data);continue
   if kind=='issue':
    jid,w,index=data;v=state[jid];j=v['job'];sm=j['sm'];s=j['stages'][v['index']]
    if issue[sm]>now:
     push(issue[sm],3,'issue',data);continue
    tx=s['streams'][w][index];done=now;levels=[];owned=[]
    for sector in tx:
     if policy=='ca' and self.l1[sm].hit(sector):level='l1';end=now+c.l1_ns
     elif sector in pending:level='merged';end=pending[sector]
     elif self.l2.hit(sector):level='l2';end=now+c.l2_ns;owned.append(sector)
     else:level='dram';end=now+c.dram_ns;owned.append(sector)
     levels.append(level);stats[level]+=1;done=max(done,end)
    for sector in owned:pending[sector]=done
    stats['loads']+=1;stats['requested_sectors']+=len(tx);stats['max_pending_sectors']=max(stats['max_pending_sectors'],len(pending));issue[sm]=now+c.issue_ns
    if record_events:log.append(dict(cta=jid,sm=sm,stage=s['id'],stream=w,index=index,issue_ns=now,done_ns=done,sectors=list(tx),levels=levels))
    push(done,0,'complete',(jid,w,index,tx,owned));continue
   if kind=='complete':
    jid,w,index,tx,owned=data;v=state[jid];j=v['job'];s=j['stages'][v['index']]
    for sector in owned:
     assert pending.pop(sector)==now;self.l2.fill(sector)
    if policy=='ca':
     for sector in tx:self.l1[j['sm']].fill(sector)
    ready=now+c.store_loop_ns
    if index+1<len(s['streams'][w]):push(ready,3,'issue',(jid,w,index+1))
    else:
     v['left']-=1;v['end']=max(v['end'],ready)
     if v['left']==0:push(v['end']+c.barrier_ns,1,'advance',jid)
  if pending or any(occupied.values()) or len(finished)!=len(jobs):raise AssertionError('leaked resources')
  return dict(schema='anns-live-v1',physical_outstanding_sector_capacity=None,shared_L2_bandwidth=None,hardware_accepted=False,payload_precomputed=False,cache_interference_state_enabled=True,cache_interference_timing_calibrated=False,makespan_ns=max(finished.values(),default=0.),queries=[dict(id=j['id'],finish_ns=finished[j['id']],response_ns=finished[j['id']]-j['arrival_ns']) for j in jobs],stats=dict(stats),stages=stages,events=log)

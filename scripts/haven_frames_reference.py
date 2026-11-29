"""Independent bounded-pipeline reference driven by observed media completions.
Checks causal scheduling and lifecycle; does not predict media readiness or hardware.
"""
from collections import defaultdict, deque
from fractions import Fraction

def audit(rows,jobs,dim,element,slots=2,qd=4,reference_scores=None,*,stage_link_model=None,stage_link_gbps=None,page_policy="strict-fifo-v1"):
 assert page_policy in ("strict-fifo-v1","eligible-fifo-v1"), "unknown page policy"
 if stage_link_model is None:
  assert stage_link_gbps is None, "bandwidth without link model"
 else:
  assert stage_link_model=="packed-v1", "unknown stage link model"
  assert type(stage_link_gbps) is int and 1<=stage_link_gbps<=1000000, "invalid stage bandwidth"
 assert rows and rows[-1]==dict(event='summary',completed=len(jobs),performance_ready=False)
 assert rows[0]['t']==0, 'all jobs available at measurement origin'
 required={(j,c):{a//4096 for a in range(c*dim*element,(c+1)*dim*element)} for j,job in enumerate(jobs) for c in job}
 wanted_pages={j:set().union(*(required[j,c] for c in job)) for j,job in enumerate(jobs)}
 live=defaultdict(set);ready=defaultdict(set);arrived=defaultdict(set);waiting=deque()
 submitted=set();request_ids=set();pending={};computed=set();planned={};reserved=set()
 expected_releases={};peak=0;macfree=0;free={'link':0,'sort':0};active=set();admitted=set();released=set();state=defaultdict(dict);expected_order=deque();last=-1
 def sort_cost(n):
  left=n;processed=0;keep=0;passes=0
  while left:
   take=min(left,256-keep);left-=take;processed+=take;keep=min(100,processed);passes+=1
  return passes*36000
 for r in rows[:-1]:
  ev=r['event'];j=r['job'];t=r['t'];assert type(j) is int and 0<=j<len(jobs)
  assert type(t) is int and t>=last
  if last>=0 and t>last:
   assert len(admitted)==len(jobs) or len(active)==slots, 'idle admission slot with queued jobs'
  if t>last and waiting:
   blocked=(len(live[waiting[0][0]])>=2 if page_policy=='strict-fifo-v1' else all(len(live[j])>=2 for j,p in waiting))
   assert len(pending)>=qd or blocked, 'idle request pump with eligible work'
  last=t
  st=state[j]
  if ev=='admit':
   assert j==len(admitted), 'admission FIFO order';admitted.add(j);active.add(j);assert len(active)<=slots
   st['admit']=t;continue
  assert j in active, 'event outside admitted lifetime'
  if ev=='reserve':
   stage=r['stage'];assert stage in ('ingress','sort','egress') and stage not in st
   predecessor={'ingress':'admit','sort':'compute','egress':'sort_done'}[stage]
   assert t==st[predecessor]
   resource='sort' if stage=='sort' else 'link';duration=sort_cost(len(jobs[j])) if stage=='sort' else 1000
   if stage!='sort' and stage_link_model=='packed-v1':
    # Independently specified logical encoding; never infer rates from trace times.
    bits=dim*64+len(jobs[j])*32 if stage=='ingress' else min(100,len(jobs[j]))*96
    exact=Fraction(bits*10**12,8*stage_link_gbps*10**9)
    duration=-(-exact.numerator//exact.denominator)
   start=max(t,free[resource]);end=start+duration
   assert (r['start'],r['end'])==(start,end);free[resource]=end;st[stage]=end
  elif ev in ('ingress','sort','egress'):
   assert ev+'_done' not in st and t==st[ev];st[ev+'_done']=t
   if ev=='ingress':waiting.extend((j,page) for page in sorted(wanted_pages[j]))
  elif ev=='submit':
   assert t>=st['ingress_done'];key=j,r['page']
   eligible=[item for item in waiting if len(live[item[0]])<2]
   expected=waiting[0] if page_policy=='strict-fifo-v1' else eligible[0]
   assert key==expected, 'request policy order';waiting.remove(key)
   assert key not in submitted and r['page'] in wanted_pages[j];submitted.add(key)
   assert r['id'] not in request_ids;request_ids.add(r['id']);pending[r['id']]=key;assert len(pending)<=qd
   live[j].add(r['page']);assert len(live[j])<=2, 'frame capacity';peak=max(peak,len(live[j]))
  elif ev=='page_done':
   assert pending.pop(r['id'])==(j,r['page']);assert r['page'] in live[j] and r['page'] not in arrived[j]
   ready[j].add(r['page']);arrived[j].add(r['page']);st['last_page_done']=t
   # Discover work from required bytes, before inspecting actual reservations.
   for c in jobs[j]:
    key=j,c
    if key not in planned and required[key]<=ready[j]:
     start=max(t,macfree);end=start+sum(1000 for _ in range(0,dim,32));macfree=end
     planned[key]=(t,start,end);expected_order.append(key)
  elif ev=='media_done':
   assert 'media_done' not in st and arrived[j]==wanted_pages[j]
   assert t==st['last_page_done'], 'media completion deadline';st['media_done']=t
  elif ev=='vector_reserve':
   key=j,r['candidate'];assert expected_order.popleft()==key and key not in reserved;reserved.add(key)
   assert (t,r['start'],r['end'])==planned[key]
  elif ev=='vector_compute':
   key=j,r['candidate'];assert key in reserved and key not in computed and t==planned[key][2] and required[key]<=ready[j];computed.add(key)
   for page in ready[j]:
    users={key for key,pages in required.items() if key[0]==j and page in pages}
    if users<=computed:expected_releases.setdefault((j,page),t)
  elif ev=='frame_release':
   page=r['page'];assert expected_releases.pop((j,page))==t;ready[j].remove(page);live[j].remove(page)
  elif ev=='compute':
   assert 'compute' not in st and 'media_done' in st and all((j,c) in computed for c in jobs[j])
   assert t==max(planned[j,c][2] for c in jobs[j]);st['compute']=t
  elif ev=='result':
   assert 'result' not in st and t==st['egress_done'];st['result']=t
   expected=sorted([sum(((c*7+x*3)%31-(17*7+x*3)%31)**2 for x in range(dim)),c] for c in jobs[j])[:100]
   if reference_scores is not None:
    assert set(reference_scores[j])==set(jobs[j])
    expected=sorted([score,c] for c,score in reference_scores[j].items())[:100]
   assert r['topk']==expected
  elif ev=='release':
   assert t==st['result'] and not live[j] and not ready[j];active.remove(j);released.add(j)
  else:raise AssertionError('unknown event')
 assert computed==reserved==set(planned)==set(required) and not pending and not expected_releases and not expected_order
 assert not waiting and not active and released==admitted==set(range(len(jobs)))
 assert all(not x for x in live.values())
 return peak

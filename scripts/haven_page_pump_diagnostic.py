"""Trace-conditioned page-pump occupancy decomposition, not a hardware predictor."""
from collections import defaultdict,deque
from fractions import Fraction
from itertools import groupby

def diagnose(rows,jobs,dim,element,qd):
 assert type(qd) is int and qd>0
 pages={j:sorted({b//4096 for c in job for b in range(c*dim*element,(c+1)*dim*element)}) for j,job in enumerate(jobs)}
 waiting=deque();live=defaultdict(set);pending={};starts={};ends={};seen=set();ingressed=set()
 intervals=dict(no_queued_page=0,qd_full=0,head_frames_full=0);hol=area=peak=0
 timeline=[r for r in rows if 't' in r];assert timeline and timeline[0]['t']==0
 assert all(type(r['t']) is int and r['t']>=0 for r in timeline)
 assert all(a['t']<=b['t'] for a,b in zip(timeline,timeline[1:]))
 groups=[(t,list(g)) for t,g in groupby(timeline,key=lambda r:r['t'])]
 for index,(t,events) in enumerate(groups):
  for r in events:
   event=r['event'];j=r.get('job')
   if event=='ingress':
    assert j not in ingressed;ingressed.add(j);waiting.extend((j,p) for p in pages[j])
   elif event=='submit':
    key=(j,r['page']);identity=r['id'];assert waiting and waiting.popleft()==key and identity not in seen
    assert r['page'] not in live[j];live[j].add(r['page']);assert len(live[j])<=2
    seen.add(identity);pending[identity]=key;starts[identity]=t;assert len(pending)<=qd
   elif event=='page_done':
    identity=r['id'];assert pending.pop(identity)==(j,r['page']);ends[identity]=t
   elif event=='frame_release':
    assert r['page'] in live[j] and (j,r['page']) not in pending.values();live[j].remove(r['page'])
   peak=max(peak,len(pending))
  if index+1==len(groups):continue
  dt=groups[index+1][0]-t;area+=len(pending)*dt
  if not waiting:intervals['no_queued_page']+=dt
  elif len(pending)==qd:intervals['qd_full']+=dt
  else:
   head=waiting[0][0];assert len(live[head])==2,'unexplained eligible-pump idle interval'
   intervals['head_frames_full']+=dt
   # A policy-eligible later job exists, but strict FIFO forbids bypass.
   if any(j!=head and len(live[j])<2 for j,p in waiting):hol+=dt
 assert not pending and not waiting and all(not slots for slots in live.values())
 assert ingressed==set(pages) and starts.keys()==ends.keys()
 assert len(starts)==sum(map(len,pages.values()))
 lifetime_sum=sum(ends[i]-t for i,t in starts.items());assert area==lifetime_sum
 elapsed=groups[-1][0];assert sum(intervals.values())==elapsed and elapsed>0
 return dict(elapsed_ps=elapsed,interval_ps=intervals,head_block_with_later_eligible_ps=hol,
   pending_page_time_ps=area,independent_lifetime_sum_ps=lifetime_sum,
   average_pending_pages=str(Fraction(area,elapsed)),peak_pending_pages=peak,
   scope='observed readiness and fixed FIFO policy; not physical causality or alternative-policy speedup')

if __name__=='__main__':
 import gzip,json,pathlib,sys
 from haven_frames_reference import audit
 source=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
 (out/'verdict.json').write_text('{"valid":false,"performance_ready":false}\n');cases=[]
 for path in sorted(source.glob('*.stdout.gz')):
  name=path.name.removesuffix('.stdout.gz');base=name.rsplit('-',1)[0]
  jobs=[list(map(int,line.split())) for line in (source/(base+'.input')).read_text().splitlines()]
  d=json.loads((source/(name+'.stderr')).read_text());m=d['model'];rows=list(map(json.loads,gzip.decompress(path.read_bytes()).splitlines()))
  assert json.loads((source/(name+'.status.json')).read_text())['exit']==0
  audit(rows,jobs,m['dimension'],m['element_bytes'],m['slots'],m['page_qd'],stage_link_model=m['stage_link_model'],stage_link_gbps=m['stage_link_GBps'])
  result=diagnose(rows,jobs,m['dimension'],m['element_bytes'],m['page_qd']);assert result['elapsed_ps']==d['elapsed_ps']
  cases.append(dict(case=name,diagnostic=result))
 assert len(cases)==24
 (out/'verdict.json').write_text(json.dumps(dict(valid=True,cases=cases,fit_performed=False,hardware_calibrated=False,paper_curve_reproduced=False,performance_ready=False),indent=2)+'\n')
 print('PASS: 24 full traces, disjoint time partition and independent request lifetime integral')

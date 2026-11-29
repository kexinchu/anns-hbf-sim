"""Independent lifecycle, byte coverage and scalar top-k oracle for online traces."""
import collections

def audit(rows, jobs, dim, size, slots=2, qd=4, compute=10000, reference_scores=None):
 assert rows and rows[-1]==dict(event='summary',completed=len(jobs),performance_ready=False)
 expected_pages=[{b//4096 for i in job for b in range(i*dim*size,(i+1)*dim*size)} for job in jobs]
 active=set();admitted=set();pending={};used_ids=set();submitted=collections.defaultdict(set)
 received=collections.defaultdict(set);stages=collections.defaultdict(dict);reservations={};resources=collections.defaultdict(list);results={};last=0
 for r in rows[:-1]:
  event=r['event'];j=r['job'];t=r['t']
  assert type(j) is int and 0<=j<len(jobs) and type(t) is int and t>=last
  last=t
  if event=='admit':
   assert j not in admitted;admitted.add(j);active.add(j);assert len(active)<=slots;stages[j]['admit']=t;continue
  assert j in active
  if event=='reserve':
   stage=r['stage'];key=(j,stage);assert key not in reservations
   predecessor={'ingress':'admit','compute':'media_done','sort':'compute','egress':'sort'}[stage]
   assert t==stages[j][predecessor]
   n=len(jobs[j]);k=min(100,n);passes=1 if n<=256 else 1+(n-256+255-k)//(256-k)
   duration={'ingress':1000,'compute':compute,'sort':36000*passes,'egress':1000}[stage]
   assert type(r['start']) is int and type(r['end']) is int
   assert r['start']>=t and r['end']-r['start']==duration
   reservations[key]=r;resources['link' if stage in ('ingress','egress') else stage].append((r['start'],r['end']))
  elif event in ('ingress','compute','sort','egress'):
   assert event not in stages[j] and t==reservations[j,event]['end'];stages[j][event]=t
  elif event=='submit':
   assert t>=stages[j]['ingress'] and 'media_done' not in stages[j]
   assert r['id'] not in used_ids and r['page'] in expected_pages[j] and r['page'] not in submitted[j]
   used_ids.add(r['id']);submitted[j].add(r['page']);pending[r['id']]=(j,r['page']);assert len(pending)<=qd
  elif event=='page_done':
   assert pending.pop(r['id'])==(j,r['page']) and r['page'] not in received[j]
   received[j].add(r['page']);stages[j]['last_page']=t
  elif event=='media_done':
   assert event not in stages[j] and received[j]==expected_pages[j] and t==stages[j]['last_page'];stages[j][event]=t
  elif event=='result':
   assert j not in results and t==stages[j]['egress']
   expected=sorted((sum((((i*7+x*3)%31)-((17*7+x*3)%31))**2 for x in range(dim)),i) for i in jobs[j])[:min(100,len(jobs[j]))]
   if reference_scores is not None:
    assert set(reference_scores[j])==set(jobs[j])
    expected=sorted((v,i) for i,v in reference_scores[j].items())[:min(100,len(jobs[j]))]
   assert r['topk']==[list(v) for v in expected];results[j]=r['topk']
  elif event=='release':
   assert j in results and t==stages[j]['egress'];active.remove(j)
  else:raise AssertionError('unknown event')
 assert not pending and not active and admitted==set(range(len(jobs))) and len(results)==len(jobs)
 for spans in resources.values():
  spans.sort();assert all(a[1]<=b[0] for a,b in zip(spans,spans[1:]))
 return results

def audit(rows,jobs,dim,element):
 required={(j,c):{a//4096 for a in range(c*dim*element,(c+1)*dim*element)} for j,job in enumerate(jobs) for c in job}
 live=collections.defaultdict(set);ready=collections.defaultdict(set);submitted=set();pending={};computed=set();reserved={};expected_releases={};peak=0;free=0;results=set();last=-1
 for r in rows:
  ev=r['event']
  if ev=='summary':continue
  j=r['job'];t=r['t'];assert t>=last;last=t
  if ev=='submit':
   key=j,r['page'];assert key not in submitted;submitted.add(key)
   assert r['id'] not in pending;pending[r['id']]=key
   live[j].add(r['page']);assert len(live[j])<=2, 'frame capacity';peak=max(peak,len(live[j]))
  elif ev=='page_done':
   assert pending.pop(r['id'])==(j,r['page']);assert r['page'] in live[j]
   assert r['page'] not in ready[j];ready[j].add(r['page'])
  elif ev=='vector_reserve':
   key=j,r['candidate'];assert key not in reserved and required[key]<=ready[j]
   start=max(free,t);end=start+sum(1000 for _ in range(0,dim,32))
   assert (r['start'],r['end'])==(start,end);free=end;reserved[key]=end
  elif ev=='vector_compute':
   key=j,r['candidate'];assert key not in computed and t==reserved[key] and required[key]<=ready[j]
   computed.add(key)
   for page in ready[j]:
    users={key for key,pages in required.items() if key[0]==j and page in pages}
    if users<=computed:expected_releases[j,page]=t
  elif ev=='frame_release':
   page=r['page'];assert expected_releases.pop((j,page))==t
   ready[j].remove(page);live[j].remove(page)
  elif ev=='compute':assert all((j,c) in computed for c in jobs[j])
  elif ev=='release':assert not live[j] and not ready[j]
  elif ev=='result':
   assert j not in results;results.add(j)
   expected=sorted([sum(((c*7+x*3)%31-(17*7+x*3)%31)**2 for x in range(dim)),c] for c in jobs[j])[:100]
   assert r['topk']==expected
 assert computed==set(required) and not pending and not expected_releases
 assert all(not x for x in live.values()) and results==set(range(len(jobs)))
 assert rows[-1]==dict(event='summary',completed=len(jobs),performance_ready=False)
 return peak

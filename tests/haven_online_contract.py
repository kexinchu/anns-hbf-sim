"""Online EventLab dependency/resource audit and causal downstream-backpressure control."""
import collections,copy,json,pathlib,subprocess,sys
exe=str(pathlib.Path(sys.argv[1]).resolve());out=pathlib.Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True)
jobs=[[0,2,4],[2,0,6],[1,3,5]];raw=''.join(' '.join(map(str,j))+'\n' for j in jobs)
(out/'input.txt').write_text(raw)

def audit(rows,slots,qd,compute):
 assert rows[-1]==dict(event='summary',completed=3,performance_ready=False)
 occupied=set();pending={};by=collections.defaultdict(dict);reads=collections.Counter();resources=collections.defaultdict(list);last=0
 for r in rows[:-1]:
  t=r['t'];j=r['job'];event=r['event'];assert t>=last;last=t
  if event=='admit':
   assert j not in occupied and 'admit' not in by[j];occupied.add(j);assert len(occupied)<=slots;by[j]['admit']=t
  else:assert j in occupied
  if event=='reserve':
   stage=r['stage'];assert stage not in by[j];assert r['start']>=t
   assert r['end']-r['start']=={'ingress':1000,'compute':compute,'sort':36000,'egress':1000}[stage]
   predecessor={'ingress':'admit','compute':'media_done','sort':'compute_done','egress':'sort_done'}[stage]
   assert t==by[j][predecessor]
   by[j][stage]=r;resources['link' if stage in ['ingress','egress'] else stage].append((r['start'],r['end']))
  elif event in ['ingress','compute','sort','egress']:
   assert t==by[j][event]['end'];assert event+'_done' not in by[j];by[j][event+'_done']=t
  elif event=='submit':
   assert t>=by[j]['ingress_done'] and r['id'] not in pending
   pending[r['id']]=(j,r['page'],t);assert len(pending)<=qd
   by[j].setdefault('first_submit',t)
  elif event=='page_done':
   owner,p,start=pending.pop(r['id']);assert owner==j and p==r['page'] and t>=start
   reads[j,p]+=1;by[j]['last_page']=t
  elif event=='media_done':
   assert t==by[j]['last_page'];assert all(reads[j,p]==jobs[j].count(p) for p in jobs[j]);by[j]['media_done']=t
  elif event=='release':
   assert t==by[j]['egress_done'];occupied.remove(j);by[j]['release']=t
 assert not pending and not occupied and len(by)==3
 assert sum(reads.values())==sum(map(len,jobs))
 for intervals in resources.values():
  intervals.sort();assert all(a[1]<=b[0] for a,b in zip(intervals,intervals[1:]))
 if slots==1:assert all(by[j]['admit']==by[j-1]['release'] for j in [1,2])
 return by

runs={};negative=0
for slots,qd,compute in [(1,1,1000),(1,1,10000000),(1,4,1000),(2,1,1000),(2,4,1000),(2,4,10000000)]:
 key=f'{slots}-{qd}-{compute}';r=subprocess.run([exe,str(slots),str(qd),str(compute)],input=raw,text=True,capture_output=True,timeout=60)
 (out/(key+'.jsonl')).write_text(r.stdout);(out/(key+'.stderr')).write_text(r.stderr);assert r.returncode==0,r.stderr
 rows=[json.loads(l) for l in r.stdout.splitlines()];runs[key]=audit(rows,slots,qd,compute)
 for event,field in [('reserve','end'),('submit','t'),('page_done','id'),('release','t')]:
  bad=copy.deepcopy(rows);target=next(x for x in bad if x['event']==event)
  target[field]=(-1 if field=='t' else target[field]+1)
  try:audit(bad,slots,qd,compute)
  except (AssertionError,KeyError):negative+=1
  else:raise AssertionError('invalid dependency trace accepted')
# Same device and data; only compute service changed. Later admitted jobs must shift.
a=runs['1-1-1000'];b=runs['1-1-10000000'];delta=9999000
assert a[0]['media_done']==b[0]['media_done']
for j in [1,2]:
 assert b[j]['admit']-a[j]['admit']==j*delta
 assert b[j]['first_submit']-a[j]['first_submit']==j*delta
for args,data in [(['1x','1','1'],raw),(['1','1','+1'],raw),(['4294967297','1','1'],raw),(['0','1','1'],raw),(['1','0','1'],raw),(['1','1','0'],raw),(['1','1','1'],'1024\n'),(['1','1','1'],'bad\n'),(['1','1','1'],'')]:
 r=subprocess.run([exe,*args],input=data,text=True,capture_output=True,timeout=5);assert r.returncode!=0;negative+=1
report=dict(online_cases=6,negative_checks=negative,compute_backpressure_delta_ps=delta,performance_ready=False)
(out/'verdict.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))

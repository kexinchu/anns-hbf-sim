import sys,pathlib,random,math,copy,json
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'gpu'))
from anns_live import LiveEngine
from payload_model import Config
c=Config(32,128,4,1,1,1,2,4,7)
def p(sec,name='p'):return dict(id=name,kind='payload',streams=[[(sec,)]])
def job(i,sm,t,stages):return dict(id=i,sm=sm,arrival_ns=t,stages=stages)
rng=random.Random(71003)
# Independent closed-form single-instruction FIFO issue oracle. No heap/cache engine.
for trial in range(200):
 jobs=[job(i,rng.randrange(3),rng.randrange(20),[p(100+i)]) for i in range(rng.randint(1,12))]
 expected={}
 for sm in range(3):
  next_issue=0
  for j in sorted((j for j in jobs if j['sm']==sm),key=lambda j:(j['arrival_ns'],j['id'])):
   at=max(j['arrival_ns'],next_issue);next_issue=at+1;expected[j['id']]=at+9
 result=LiveEngine(c).run(jobs,resident_ctas_per_sm=20)
 assert all(q['finish_ns']==expected[q['id']] for q in result['queries'])
# Independent list-based cache reference, completion before next dependent issue.
for trial in range(200):
 seq=[rng.randrange(6) for _ in range(20)];l1=[];l2=[];levels=[];elapsed=0
 for sec in seq:
  level='l1' if sec in l1 else 'l2' if sec in l2 else 'dram';levels.append(level);elapsed+={'l1':2,'l2':4,'dram':7}[level]+1
  if level!='l1':
   if sec in l2:l2.remove(sec)
   l2.append(sec);l2=l2[-4:]
  l1=[sec]
 j=job(0,0,0,[dict(id='p',kind='payload',streams=[[(x,) for x in seq]])]);r=LiveEngine(c).run([j],record_events=True)
 assert r['makespan_ns']==elapsed+1 and [e['levels'][0] for e in r['events']]==levels
# Causal cross-CTA eviction: same query changes because another CTA touches its SM cache.
a=job(0,0,0,[p(0,'first'),dict(id='gap',kind='compute',service_ns=12),p(0,'again')]);b=job(1,0,10,[p(1)])
one=LiveEngine(c).run([a],resident_ctas_per_sm=2,record_events=True);two=LiveEngine(c).run([a,b],resident_ctas_per_sm=2,record_events=True)
assert one['events'][-1]['levels']==['l1'];assert [e for e in two['events'] if e['cta']==0][-1]['levels']==['l2']
assert two['queries'][0]['finish_ns']>one['queries'][0]['finish_ns']
r=LiveEngine(c).run([job(0,0,0,[p(0)]),job(1,1,1,[p(0)])],record_events=True)
assert r['stats']['dram']==1 and r['stats']['merged']==1
r=LiveEngine(c).run([job(0,0,0,[p(0)]),job(1,1,10,[p(0)])],record_events=True);assert r['events'][1]['levels']==['l2']
neg=0
bad=[]
bad.append([a,a]);x=copy.deepcopy(a);x['stages'][0]['service_ns']=4;bad.append([x]);x=copy.deepcopy(a);x['stages'][0]['streams']=[[(1,1)]];bad.append([x]);x=copy.deepcopy(a);x['stages'][1]['service_ns']=-1;bad.append([x]);x=copy.deepcopy(a);x['stages'][1]['kind']='whole_gpu';bad.append([x]);x=copy.deepcopy(a);x['stages'][1]['id']='first';bad.append([x]);x=copy.deepcopy(a);x['arrival_ns']=float('nan');bad.append([x])
for jobs in bad:
 try:LiveEngine(c).run(jobs)
 except ValueError:neg+=1
 else:raise AssertionError('invalid model input accepted')
print(json.dumps(dict(issue_oracles=200,cache_oracles=200,cross_CTA_eviction_changes_query_time=True,shared_L2_merge_and_SM_isolation=True,negatives=neg,hardware_accepted=False)))

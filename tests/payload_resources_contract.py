"""Independent list/set oracle; synthetic units only, no hardware fitting."""
import pathlib,sys,random,json
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'gpu'))
from payload_resources_v5 import Resources
# No implementation Cache or Counter in the reference model.
class Ref:
 def __init__(self):self.l1=[[],[]];self.l2=[];self.pending={};self.ids=set()
 def touch(self,a,s,cap):
  if s in a:a.remove(s)
  a.append(s)
  while len(a)>cap:a.pop(0)
 def submit(self,r,sm,s,p):
  if p=='ca' and s in self.l1[sm]:self.touch(self.l1[sm],s,2);self.ids.add(r);return 'l1'
  if s in self.pending:self.pending[s][1].append((r,sm,p));self.ids.add(r);return 'merged'
  if sum(v[0]==sm for v in self.pending.values())>=2 or len(self.pending)>=3:return 'blocked'
  result='l2' if s in self.l2 else 'dram'
  if result=='l2':self.touch(self.l2,s,4)
  self.pending[s]=[sm,[(r,sm,p)]];self.ids.add(r);return result
 def complete(self,s):
  owner,rows=self.pending.pop(s);self.touch(self.l2,s,4)
  for r,sm,p in rows:
   if p=='ca':self.touch(self.l1[sm],s,2)
  return [r for r,_,_ in rows]
rng=random.Random(20261204);operations=0
for trial in range(200):
 e=Resources(sms=2,per_sm_sectors=2,device_sectors=3,l1_bytes=64,l2_bytes=128);ref=Ref();rid=0
 for _ in range(100):
  if ref.pending and rng.random()<.35:
   s=rng.choice(list(ref.pending));assert e.complete(s)==ref.complete(s)
  else:
   sm=rng.randrange(2);s=rng.randrange(12);p=rng.choice(['ca','cg'])
   assert e.submit(rid,sm,s,p)==ref.submit(rid,sm,s,p);rid+=1
  e.check();assert [list(c.entries) for c in e.l1]==ref.l1;assert list(e.l2.entries)==ref.l2;operations+=1
 for s in list(ref.pending):assert e.complete(s)==ref.complete(s)
 assert e.check() and not e.waiters and e.credits_acquired==e.credits_released
# Explicit cross-SM merge, owner release, blocked retry, no hidden launch drain.
e=Resources(sms=2,per_sm_sectors=1,device_sectors=1,l1_bytes=32,l2_bytes=64)
assert e.submit(0,0,7)=='dram';assert e.submit(1,1,7)=='merged';assert e.submit(2,1,8)=='blocked'
negatives=0
def reject(fn):
 global negatives
 try:fn()
 except ValueError:negatives+=1
 else:raise AssertionError('negative accepted')
reject(lambda:e.dependent_launch([1]));assert len(e.waiters)==2
assert e.complete(7)==[0,1];assert e.submit(2,1,8)=='dram';e.complete(8)
assert e.submit(3,0,7)=='l1';e.dependent_launch([0]);assert e.submit(4,0,7)=='l2';e.complete(7)
# Interference evicts local SM cache only, shared L2 is explicit.
assert 8 in e.l1[1].entries and 8 not in e.l1[0].entries
for fn in [lambda:e.submit(4,0,9),lambda:e.complete(99),lambda:e.submit(10,2,9),lambda:e.submit(10,0,-1),lambda:e.submit(10,0,9,'typo'),lambda:e.dependent_launch([]),lambda:e.dependent_launch([0,0]),lambda:Resources(sms=2,per_sm_sectors=0,device_sectors=1,l1_bytes=32,l2_bytes=64),lambda:Resources(sms=2,per_sm_sectors=1,device_sectors=1,l1_bytes=33,l2_bytes=64)]:reject(fn)
print(json.dumps(dict(independent_schedules=200,operations=operations,negatives=negatives,resource_conservation=True,hardware_accepted=False)))

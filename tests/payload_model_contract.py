"""Independent tick-step scheduler (no caches) vs event model; hand cache oracles.
Synthetic time values in this test are NOT hardware calibration parameters.
"""
import sys,pathlib,random
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'gpu'))
from payload_model import Config,Engine,instructions,sectors
from dataclasses import replace
base=Config(0,0,2,1,2,3,2,5,7)
def reference(lengths,slots):
 left=list(lengths);ready=[0]*len(left);active={};tick=0;issue=0;end=0
 while any(left) or active:
  for w,done in list(active.items()):
   if done==tick:del active[w];ready[w]=tick+2;end=max(end,tick+2)
  candidates=[w for w in range(len(left)) if left[w] and w not in active and ready[w]<=tick]
  if candidates and len(active)<slots and tick>=issue:
   # Independent scan of all warp state, rather than heap manipulation.
   w=min(candidates,key=lambda w:(ready[w],w));left[w]-=1;active[w]=tick+7;issue=tick+1
  tick+=1
 return end+3
rng=random.Random(39)
for _ in range(150):
 lengths=[rng.randint(0,7) for _ in range(rng.randint(1,8))];slots=rng.randint(1,4)
 streams=[[(w*1000+i,) for i in range(n)] for w,n in enumerate(lengths)]
 v=Engine(replace(base,slots=slots)).stage(streams)
 assert v['ns']==reference(lengths,slots),(lengths,slots,v['ns'],reference(lengths,slots))
 assert v['stats']['max_active']<=slots
# Completion-side fill: concurrent duplicate misses merge, then a later load hits.
e=Engine(replace(base,l1_bytes=32,l2_bytes=64,slots=2));v=e.stage([[(1,),(1,)],[(1,)]]);assert v['stats']['dram_sectors']==1 and v['stats']['merged_sectors']==1 and v['stats']['l1_hits']==1
assert e.stage([[(2,)]] )['stats']['dram_sectors']==1
assert e.stage([[(1,)]] )['stats']['l2_hits']==1
assert sectors(list(range(0,128,4)))==(0,1,2,3)
assert sectors([0]*32)==(0,)
s=instructions([1,7,9]);assert [len(x) for x in s]==[3]*4
assert sum(len(tx) for warp in s for tx in warp)*32==3*512
assert [len(x) for x in instructions([1,7],True)]==[1,1,0,0]
# Finite slots must expose dependent waves; bandwidth is not a fitting parameter.
a=Engine(replace(base,slots=1)).stage(s);b=Engine(replace(base,slots=4)).stage(s);assert a['ns']>b['ns']
for fn in [lambda:replace(base,slots=0),lambda:replace(base,l1_bytes=1),lambda:replace(base,l1_ns=float('nan')),lambda:replace(base,dram_ns=-1),lambda:sectors([1]),lambda:sectors([]),lambda:instructions([-1]),lambda:instructions([1000000]),lambda:instructions([0],warps=0),lambda:instructions(list(range(5)),True),lambda:Engine(base).stage([[(1,1)]])]:
 try:fn()
 except ValueError:pass
 else:raise AssertionError('negative accepted')
print('PASS: 150 independent scheduler cases, cache fill/merge/eviction, byte conservation, slot sensitivity, 11 negatives')
# Regression: completing a full slot set must never reset issue time to an older ready timestamp.
streams=[[(w*1000+i,) for i in range(n)] for w,n in enumerate([4,6,0,3])]
v=Engine(base).stage(streams);assert v['ns']==65
assert [e['issue_ns'] for e in v['events']]==sorted(e['issue_ns'] for e in v['events'])
# Independent list-based LRU oracle for serial cache transitions.
e=Engine(replace(base,l1_bytes=64,l2_bytes=128,slots=1));l1=[];l2=[]
def touch(cache,key,cap):
 if key in cache:cache.remove(key)
 cache.append(key)
 if len(cache)>cap:cache.pop(0)
for sec in [rng.randrange(7) for _ in range(200)]:
 if sec in l1:level='l1_hits';latency=2
 elif sec in l2:level='l2_hits';latency=5
 else:level='dram_sectors';latency=7
 if level!='l1_hits':touch(l2,sec,4)
 touch(l1,sec,2)
 v=e.stage([[(sec,)]]);assert v['stats'][level]==1 and v['ns']==latency+2+3
print('PASS monotonic-issue regression and 200 independent cache-transition cases')

import pathlib,sys,random
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'gpu'))
from payload_model import Config
from payload_model_v4 import KernelEngine
cfg=Config(256,1024,4,1,2,3,2,5,7)
e=KernelEngine(cfg);e.begin_kernel(1);assert e.stage([[(1,)]])['stats']['dram_sectors']==1
assert e.stage([[(1,)]])['stats']['l1_hits']==1;e.end_kernel()
e.begin_kernel(1);v=e.stage([[(1,)]]);assert v['stats']['l2_hits']==1 and v['ns']==10;e.end_kernel()
e.begin_kernel(1,'cg');assert e.stage([[(1,)]])['stats']['l2_hits']==1;assert e.stage([[(1,)]])['stats']['l2_hits']==1;e.end_kernel()
# An independently stepped scheduler, with one dependent instruction per resident warp.
def reference(lengths):
 ready=[0]*len(lengths);remaining=list(lengths);active={};now=0;next_issue=0;end=0
 while any(remaining) or active:
  for w,t in list(active.items()):
   if t==now:del active[w];ready[w]=now+2;end=max(end,now+2)
  can=[w for w in range(len(lengths)) if remaining[w] and w not in active and ready[w]<=now]
  if can and now>=next_issue:
   w=min(can,key=lambda w:(ready[w],w));remaining[w]-=1;active[w]=now+7;next_issue=now+1
  now+=1
 return end+3
rng=random.Random(404)
for _ in range(100):
 w=rng.randint(1,8);lengths=[rng.randint(0,7) for _ in range(w)];e=KernelEngine(cfg);e.begin_kernel(w)
 stream=[[(10000*j+i,) for i in range(n)] for j,n in enumerate(lengths)];v=e.stage(stream);assert v['ns']==reference(lengths),(lengths,v['ns']);assert v['stats']['max_active']<=w;e.end_kernel()
e=KernelEngine(cfg);e.begin_kernel(8);v=e.stage([[(100*j,)] for j in range(8)]);assert v['stats']['max_active']>4;e.end_kernel()
for fn in [lambda:e.stage([[(1,)]]),lambda:e.end_kernel(),lambda:e.begin_kernel(0),lambda:e.begin_kernel(9),lambda:e.begin_kernel(1,'typo')]:
 try:fn()
 except ValueError:pass
 else:raise AssertionError('negative accepted')
e.begin_kernel(4)
for fn in [lambda:e.begin_kernel(4),lambda:e.stage([[(1,)]])]:
 try:fn()
 except ValueError:pass
 else:raise AssertionError('negative accepted')
print('PASS: launch/cache-policy oracles, 100 independent residency schedules, >4 in-flight witness, 7 negatives')

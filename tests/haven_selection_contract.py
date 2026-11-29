"""Independent full-sort oracle, exhaustive small ties, randomized larger queues."""
import itertools,json,pathlib,random,sys
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'scripts'))
from haven_selection import select
rng=random.Random(29112026);cases=0

def check(scores,k,width):
 global cases
 got,c=select(scores,k,width)
 assert got==sorted(scores)[:k]
 assert c['max_entries']<=width
 log=width.bit_length()-1
 assert c['comparators']==c['passes']*(width//2)*log*(log+1)//2
 # An independent capacity recurrence gives the minimal passes of this policy.
 expected=1 if len(scores)<=width else 1+(len(scores)-width+width-k-1)//(width-k)
 assert c['passes']==expected
 cases+=1
for n in range(1,7):
 for vals in itertools.product(range(3),repeat=n):
  for k in range(1,min(n,3)+1):check(list(zip(vals,range(n))),k,4)
for n in [100,255,256,257,512,1024,2048]:
 for k in [1,10,100,255]:
  if k<=n:check([(rng.randrange(13),i) for i in rng.sample(range(n),n)],k,256)
negative=0
for scores,k,w in [([],1,256),([(0,0)],0,256),([(0,0)],2,256),([(0,0)],1,255),([(0,0)],1,1),([(0,0),(1,0)],1,256),([(float('nan'),0)],1,256),([(float('inf'),0)],1,256),([(-1,0)],1,256),([(0,True)],1,256),([(0,-1)],1,256),([(0,i) for i in range(256)],256,256)]:
 try:select(scores,k,w)
 except ValueError:negative+=1
 else:raise AssertionError('invalid selector input accepted')
result=dict(oracle_cases=cases,negative_cases=negative,performance_ready=False)
print(json.dumps(result))
if len(sys.argv)>1:pathlib.Path(sys.argv[1]).write_text(json.dumps(result,indent=2)+'\n')

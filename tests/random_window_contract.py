"""Retained traces, independent conservation arithmetic, and adversarial inputs."""
import copy,gzip,pathlib,sys
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from random_window_audit import load,analyze,prefix_equal,sweep,clipped
base=ROOT/'calibration/turnover-v3/20261124/results'
assert sweep([(0,10),(5,15)],[0,5,10,15],2)==[5,10,5]
assert [clipped([(0,10),(5,15)],a,b) for a,b in [(0,5),(5,10),(10,15)]]==[5,10,5]
try:sweep([(0,10),(5,15)],[0,15],1)
except AssertionError:pass
else:raise AssertionError('overcapacity accepted')
rejected=0
for mode in ['service-v2','payload-v3']:
 for size in [256,4096]:
  stem=f'{mode}-{size}-3072-random';rows=load(base/(stem+'.jsonl.gz'));addresses=list(map(int,gzip.open(base/(stem+'.input.gz'),'rt').read().split()))
  original=analyze(rows,addresses,size);assert not original['first_four_pass_5pct'],'historical verdict changed'
  for kind,field in [('request','submit_ps'),('request','id'),('sense-finish','ps'),('sense-finish','page'),('summary','senses')]:
   bad=copy.deepcopy(rows)
   x=next(x for x in bad if x['kind']==kind or x.get('action')==kind);x[field]+=1
   try:analyze(bad,addresses,size)
   except (AssertionError,KeyError):rejected+=1
   else:raise AssertionError('corruption accepted')
  for field,value in [('bytes',4096 if size==256 else 256),('qd',1),('hot',1),('dependent',1),('peak',1)]:
   bad=copy.deepcopy(rows);bad[-1][field]=value
   try:analyze(bad,addresses,size)
   except AssertionError:rejected+=1
   else:raise AssertionError('mismatched run metadata accepted: '+field)
  for bad in [rows[1:],list(reversed(rows[:-1]))+[rows[-1]]]:
   try:analyze(bad,addresses,size)
   except (AssertionError,KeyError):rejected+=1
   else:raise AssertionError('missing/reversed event accepted')
  bad=copy.deepcopy(rows);next(x for x in bad if x['kind']=='request')['complete_ps']+=1
  try:prefix_equal(rows,bad)
  except AssertionError:rejected+=1
  else:raise AssertionError('changed prefix accepted')
assert rejected==52
print('PASS: four historical failures preserved; two independent area methods; 52 trace/metadata mutations and one overcapacity rejected')

# Third oracle: explicit integer-tick occupancy, independent of interval clipping
# and boundary sweep. Include tied endpoints, zero-length and cross-window work.
import random
rng=random.Random(20261129)
for case in range(300):
 intervals=[tuple(sorted((rng.randrange(41),rng.randrange(41)))) for _ in range(rng.randrange(1,25))]
 bounds=sorted({0,40,*[rng.randrange(41) for _ in range(8)]})
 occupancy=[sum(a<=t<b for a,b in intervals) for t in range(40)]
 expected=[sum(occupancy[a:b]) for a,b in zip(bounds,bounds[1:])]
 assert sweep(intervals,bounds,len(intervals))==expected
 assert [clipped(intervals,a,b) for a,b in zip(bounds,bounds[1:])]==expected
 # Exact unit and origin changes must preserve the same accounting.
 assert sweep([(a*7+11,b*7+11) for a,b in intervals],[t*7+11 for t in bounds],len(intervals))==[v*7 for v in expected]
 peak=max(occupancy)
 if peak:
  try:sweep(intervals,bounds,peak-1)
  except AssertionError:pass
  else:raise AssertionError('random overcapacity accepted')
print('PASS: 300 independent tick-oracle and time-transform cases; peak-minus-one negatives')

# Audit the separately frozen longer-stream archives in normal CI.
import runpy
runpy.run_path(str(ROOT/"tests/random_window_long_contract.py"),run_name="__main__")

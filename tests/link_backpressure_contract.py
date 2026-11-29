"""Predict finite egress from cache-hit arrivals, not observed response readiness.

Restricted to ordered, normal, hot 64B reads and zero-copy cache->egress.
The cache and link times are model inputs, not hardware calibration.
"""
import copy,json,pathlib,subprocess,sys
exe,out=sys.argv[1],pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
r=subprocess.run([exe],capture_output=True,text=True,timeout=60)
(out/'trace.jsonl').write_text(r.stdout);(out/'stderr.txt').write_text(r.stderr)
assert r.returncode==0,r.stderr

sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'scripts'))
from link_backpressure_reference import check

cases=[];current=None
for line in r.stdout.splitlines():
 x=json.loads(line)
 if x['kind']=='case':
  assert current is None;current=[x,[]]
 elif x['kind']=='event':
  assert current is not None;current[1].append(x)
 elif x['kind']=='done':
  assert current is not None;cases.append((*current,x));current=None
 else:raise AssertionError('unknown record')
assert current is None and len(cases)==18
assert {(c['v3'],c['slots'],c['fixed_ps']) for c,e,d in cases}=={(v,s,f) for v in (0,1) for s in (1,2,8) for f in (0,10000,100000)}
results=[check(*case) for case in cases]
negative=0
for cfg,events,done in cases:
 # A trace can retain nonoverlap and correct flight duration but have a 1ps idle bubble.
 bad=copy.deepcopy(events)
 key=next((e['channel'],e['id']) for e in reversed(bad) if e['action']=='response-issue')
 for e in bad:
  if (e['channel'],e['id'])==key and e['action'] in ('response-issue','delivered'):e['ps']+=1
 for altered in ((cfg,bad,done),(dict(cfg,fixed_ps=cfg['fixed_ps']+1),events,done)):
  try:check(*altered)
  except AssertionError:negative+=1
  else:raise AssertionError('broken timing accepted')
 # With fixed>0 and exhausted slots, early release changes readiness.
 if cfg['fixed_ps']:
  try:check(dict(cfg,slots=cfg['slots']+1),events,done)
  except AssertionError:negative+=1
  else:raise AssertionError('wrong finite capacity accepted')
assert negative==48
(out/'verdict.json').write_text(json.dumps(dict(cases=results,negative_cases=negative,
  hardware_calibrated=False,performance_ready=False,scope='hot ordered finite-egress recurrence from observed cache hits'),indent=2)+'\n')
print('PASS: 18 actual cases / 2304 commands; independent ready/issue/delivery prediction; 48 negatives')

"""Independent all-window rational check and failures beyond the old four windows."""
import copy,gzip,pathlib,sys
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from random_window_audit import load,analyze
from random_window_long import audit,protocol
out=ROOT/'calibration/random-window-v2'
results=audit(out)
assert len(results['cases'])==4
addresses=list(map(int,gzip.open(out/'input.gz','rt').read().split()))
rejected=0
for c in results['cases']:
 assert len(c['audit']['windows'])==8
 assert len(c['audit']['consecutive_triples'])==5
 rows=load(out/f"{c['mode']}-{c['bytes']}.jsonl.gz")
 # Mutate the LAST completion, well outside the first four measured windows.
 bad=copy.deepcopy(rows)
 late=[r for r in bad if r['kind']=='request'][-1];late['id']=10000
 variants=[bad,rows[:-1],rows[:-2]+rows[-1:]]
 bad=copy.deepcopy(rows);bad[-1]['qd']=64;variants.append(bad)
 for v in variants:
  try:analyze(v,addresses,c['bytes'],128,8)
  except (AssertionError,KeyError):rejected+=1
  else:raise AssertionError('late/summary corruption accepted')
assert rejected==16
print('PASS: 32 windows, 20 rational triple differentials; 16 late/summary corruptions rejected; no physical calibration claim')

# Fail closed on fewer rounds, fewer cases, a changed arrival window, or fit leakage.
import tempfile,json
with tempfile.TemporaryDirectory() as tmp:
 target=pathlib.Path(tmp);p=json.loads((out/'protocol.json').read_text())
 for field,value in [('rounds',4),('tail_guard_requests',0),('qd',64),('modes',[]),('request_bytes',[256]),('seed',314159),('fit_data',['validation']),('performance_ready',True),
                     ('criterion','max/min <= 1.5'),('arrival','open loop'),
                     ('mapping','one bank'),('window','best three windows'),
                     ('validation_seed_not_used_for_fitting',False),
                     ('frozen_before_execution',False),('baseline_failures_reclassified',True),
                     ('qd',128.0),('hardware_calibrated',0),('extra_gate_override',True)]:
  bad=copy.deepcopy(p);bad[field]=value;(target/'protocol.json').write_text(json.dumps(bad))
  try:protocol(target)
  except AssertionError:pass
  else:raise AssertionError('changed frozen protocol accepted')
print('PASS: 18 frozen-protocol negatives rejected')

# Timeout preservation: do not wait 1800s and do not launch a real process.
from unittest.mock import patch
import subprocess
from random_window_long import run
with tempfile.TemporaryDirectory() as tmp:
 target=pathlib.Path(tmp);(target/'protocol.json').write_bytes((out/'protocol.json').read_bytes())
 (target/'diagnosis.json').write_text('{"valid":true}')
 exe=target/'fake-binary';exe.write_bytes(b'not executed')
 error=subprocess.TimeoutExpired(['fake'],1800,output=b'partial stdout',stderr=b'partial stderr')
 with patch('random_window_long.subprocess.run',side_effect=error):
  try:run(target,exe)
  except subprocess.TimeoutExpired:pass
  else:raise AssertionError('timeout swallowed')
 assert not json.loads((target/'diagnosis.json').read_text())['valid']
 assert gzip.decompress((target/'service-v2-256.jsonl.gz').read_bytes())==b'partial stdout'
 assert (target/'service-v2-256.stderr').read_bytes()==b'partial stderr'
 status=json.loads((target/'service-v2-256.status.json').read_text())
 assert status['exit'] is None and status['timed_out']
 try:audit(target)
 except AssertionError:pass
 else:raise AssertionError('timed-out run accepted')
print('PASS: timeout output retained and stale success invalidated')

# A resume cannot relaunch a failed case or mix a new binary/input into old output.
with tempfile.TemporaryDirectory() as tmp:
 target=pathlib.Path(tmp);(target/'protocol.json').write_bytes((out/'protocol.json').read_bytes())
 exe=target/'fake-binary';exe.write_bytes(b'not executed')
 import hashlib
 (target/'binary.json').write_text(json.dumps({'sha256':hashlib.sha256(b'other binary').hexdigest()}))
 with patch('random_window_long.subprocess.run') as launch:
  try:run(target,exe)
  except AssertionError:pass
  else:raise AssertionError('changed binary accepted')
  launch.assert_not_called()
 (target/'binary.json').write_text(json.dumps({'sha256':hashlib.sha256(exe.read_bytes()).hexdigest()}))
 (target/'input.gz').write_bytes(gzip.compress(b'0\n',mtime=0))
 with patch('random_window_long.subprocess.run') as launch:
  try:run(target,exe)
  except AssertionError:pass
  else:raise AssertionError('changed input accepted')
  launch.assert_not_called()
 (target/'input.gz').write_bytes((out/'input.gz').read_bytes())
 (target/'service-v2-256.status.json').write_text('{"exit":null,"timed_out":true}')
 with patch('random_window_long.subprocess.run') as launch:
  try:run(target,exe)
  except AssertionError:pass
  else:raise AssertionError('failed attempt overwritten')
  launch.assert_not_called()
print('PASS: three resume provenance/failure negatives rejected before execution')

# CPU budget is distinct from simulated-time criteria and frozen before launch.
with tempfile.TemporaryDirectory() as tmp:
 target=pathlib.Path(tmp);(target/'protocol.json').write_bytes((out/'protocol.json').read_bytes())
 exe=target/'fake-binary';exe.write_bytes(b'not executed')
 for value in (True,0,-1,7200.0,86401):
  with patch('random_window_long.subprocess.run') as launch:
   try:run(target,exe,value)
   except AssertionError:pass
   else:raise AssertionError('invalid execution budget accepted')
   launch.assert_not_called()
 def timeout(*args,**kwargs):
  assert kwargs['timeout']==7200
  assert json.loads((target/'execution.json').read_text())['cpu_wall_limit_seconds']==7200
  assert (target/'protocol.json').read_bytes()==(out/'protocol.json').read_bytes()
  raise subprocess.TimeoutExpired(args[0],7200,output=b'late prefix',stderr=b'diagnostic')
 with patch('random_window_long.subprocess.run',side_effect=timeout):
  try:run(target,exe,7200)
  except subprocess.TimeoutExpired:pass
  else:raise AssertionError('timeout accepted')
 assert json.loads((target/'service-v2-256.status.json').read_text())['wall_limit_seconds']==7200
 assert gzip.decompress((target/'service-v2-256.jsonl.gz').read_bytes())==b'late prefix'
 for value in (1800,7201):
  with patch('random_window_long.subprocess.run') as launch:
   try:run(target,exe,value)
   except AssertionError as e:assert 'budget changed' in str(e)
   else:raise AssertionError('resume budget changed')
   launch.assert_not_called()
 manifest=json.loads((target/'execution.json').read_text());manifest['cpu_wall_limit_seconds']=7200.0
 (target/'execution.json').write_text(json.dumps(manifest))
 with patch('random_window_long.subprocess.run') as launch:
  try:run(target,exe,7200)
  except AssertionError:pass
  else:raise AssertionError('typed budget mutation accepted')
  launch.assert_not_called()
print('PASS: frozen CPU budget, five invalid budgets, three resume mutations and timeout evidence')

# Never accept bool/float zero or a timeout with a stale exit=0 at either entry.
with tempfile.TemporaryDirectory() as tmp:
 target=pathlib.Path(tmp)
 for name in ('protocol.json','input.gz'):(target/name).write_bytes((out/name).read_bytes())
 exe=target/'fake-binary';exe.write_bytes(b'not executed')
 for status in ({'exit':False},{'exit':0.0},{'exit':0,'timed_out':True}):
  (target/'service-v2-256.status.json').write_text(json.dumps(status))
  try:audit(target)
  except AssertionError:pass
  else:raise AssertionError('invalid completion accepted by audit')
  with patch('random_window_long.subprocess.run') as launch:
   try:run(target,exe)
   except AssertionError:pass
   else:raise AssertionError('invalid completion accepted by resume')
   launch.assert_not_called()
print('PASS: three invalid completion statuses rejected by both audit and resume')

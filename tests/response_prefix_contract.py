"""Regression for actual same-tick arbitration discovered in QD128 traces."""
import gzip,json,pathlib,sys
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from response_queue_reference import predict
base=ROOT/'calibration/response-prefix-v1'
assert json.loads((base/'verdict.json').read_text())['valid'] is False
report=json.loads((base/'causal-verdict.json').read_text())
assert report['valid'] and not report['full_long_run'] and not report['performance_ready']
for c in report['cases']:
 mode=c['mode'];status=json.loads((base/f'{mode}.status.json').read_text())
 assert type(status['exit']) is int and status['exit']==0
 assert gzip.decompress((base/f'{mode}.stdout.gz').read_bytes())==gzip.decompress((ROOT/f'calibration/check-scan-v1/{mode}-4096-after.jsonl.gz').read_bytes())
 assert (base/f'{mode}.stderr.txt').read_bytes()==(ROOT/f'calibration/check-scan-v1/{mode}-4096-after.stderr').read_bytes()
 rows=[json.loads(l) for l in gzip.open(base/f'{mode}.events.jsonl.gz','rt')]
 predicted=predict(rows,((64 if mode=='payload-v3' else 80)*1000+93)//94)
 assert sum(map(len,predicted.values()))==c['commands']==131072
 seen=set();late=0
 for r in rows:
  key=r['channel'],r['ps']
  if r['action']=='response-issue':seen.add(key)
  if r['action']=='egress-ready' and key in seen:late+=1
 assert late==c['late_same_tick_ready']>0
print('PASS: 262144 command predictions, two exact archived prefix pairs; original reference failure retained')

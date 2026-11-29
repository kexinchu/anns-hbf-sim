import gzip,json,pathlib,sys
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from response_resources import account
# One serial server; fixed latency100, two egress leases. Full for100ps.
rows=[{'action':a,'ps':t,'channel':0,'id':i} for a,t,i in [
 ('egress-ready',0,0),('response-issue',0,0),('egress-ready',10,1),
 ('response-issue',10,1),('delivered',110,0),('delivered',120,1)]]
w=account(rows,10,2)[0]
assert w=={'channel':0,'commands':2,'egress_peak':2,'egress_residence_ps':220,
 'queue_wait_ps':0,'egress_full_ps':100,'serialization_busy_ps':20}
for bad,cap in [(rows,1),(rows[:-1],2),(rows+[rows[-1]],2)]:
 try:account(bad,10,cap)
 except AssertionError:pass
 else:raise AssertionError('invalid resource trace accepted')
reports=[]
for mode in ('service-v2','payload-v3'):
 rows=[json.loads(l) for l in gzip.open(ROOT/f'calibration/response-prefix-v1/{mode}.events.jsonl.gz','rt')]
 serial=((64 if mode=='payload-v3' else 80)*1000+93)//94
 channels=account(rows,serial)
 # Independent interval sums reconstructed from command IDs, no occupancy counter.
 events={}
 for r in rows:
  if r['action'] in ('egress-ready','response-issue','delivered'):
   events.setdefault((r['channel'],r['id']),{})[r['action']]=r['ps']
 for c in channels:
  cmds=[v for (ch,_),v in events.items() if ch==c['channel']]
  assert sum(v['delivered']-v['egress-ready'] for v in cmds)==c['egress_residence_ps']
  assert sum(v['response-issue']-v['egress-ready'] for v in cmds)==c['queue_wait_ps']
 assert sum(c['commands'] for c in channels)==131072
 assert max(c['egress_peak'] for c in channels)==8
 try:account(rows,serial,7)
 except AssertionError as e:assert 'egress capacity' in str(e)
 else:raise AssertionError('seven-slot countermodel accepted')
 reports.append({'mode':mode,'channels':channels})
if len(sys.argv)>1:pathlib.Path(sys.argv[1]).write_text(json.dumps({'cases':reports,'performance_ready':False,'hardware_calibrated':False,'causal_parent_attribution':False},indent=2)+'\n')
print('PASS: hand resource ledger, 32 channel integrals, 262144 command intervals; 5 capacity/leak/duplicate negatives')

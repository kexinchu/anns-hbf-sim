import socket,json,multiprocessing as mp,hashlib
from pathlib import Path
from shared_adapter import run_case,R
assert socket.gethostname().startswith('cloudsys')
D=Path(__file__).resolve().parent;O=D/'pilot';O.mkdir(exist_ok=True)
f=json.loads((R/'candidate_final_frozen.json').read_text())['selections']['gorder']
jobs=[]
for mode in ['persistent_serial_lane1','dispatch_microbatch_max32']:
 for rate in [1000,2000,4000,8000,16000,32000,64000]:
  for family in ['ordinary','candidate','demand']:
   s=dict(f['candidate' if family=='candidate' else 'ordinary']['spec'])
   if family=='demand':s.update(queue_k=0,pin_fraction=0.)
   jobs.append((mode,rate,family,s))
def task(job):
 mode,rate,family,s=job
 rec=run_case('validation','gorder',s,mode,rate,20261117,limit=32,warmup_cycles=1,measure_cycles=2)
 name=f'{mode}_{rate}_{family}';(O/f'{name}.json').write_text(json.dumps(rec))
 return dict(mode=mode,rate=rate,family=family,metrics=rec['metrics'],global_stats=rec['result']['global'],wall_seconds=rec['wall_seconds'],file=str(O/f'{name}.json'))
out=[]
with mp.get_context('fork').Pool(8) as pool:
 for r in pool.imap_unordered(task,jobs):
  out.append(r);(D/'capacity_pilot.json').write_text(json.dumps(out,indent=2))
  m=r['metrics'];print(r['mode'],r['rate'],r['family'],round(m['completed_qps']),round(m['p99_response_us']),m['stability_classification'],round(r['wall_seconds'],2),flush=True)
print('CAPACITY_PILOT_COMPLETE',flush=True)

"""C4 launch-model acceptance uses frozen C3 coefficients without refitting.
No ANN validation timing is used to fit payload service or bandwidth.
"""
import argparse,pathlib,json,hashlib,ast,sys,statistics,time
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'gpu'))
from payload_model import Config,instructions
from payload_model_v4 import KernelEngine
p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--micro',required=True);p.add_argument('--nonpayload-model',required=True);p.add_argument('--out',required=True);p.add_argument('--frozen-c3',required=True);a=p.parse_args()
r=pathlib.Path(a.input);micro=pathlib.Path(a.micro);o=pathlib.Path(a.out)
# Required measured input must exist before creating an output or verdict.
rows=json.loads((micro/'samples.json').read_text());mp=json.loads((micro/'protocol.json').read_text());pr=json.loads((r/'protocol.json').read_text());npmodel=json.loads(pathlib.Path(a.nonpayload_model).read_text());qids=pr['qids']
assert mp['complete'] and mp['checksum_checks']==880 and len(rows)==176
assert qids[:16]==mp['training_query_ids']==npmodel['fit'] and qids[16:]==npmodel['validation']
original=json.loads(pathlib.Path(a.frozen_c3).read_text());assert original['fit_queries']==qids[:16] and original['validation_queries']==qids[16:]
cfg=Config(**original['config'])
o.mkdir(parents=True,exist_ok=False)
frozen=dict(schema='resident-c4-launch-v1',config=vars(cfg),source_c3_sha256=hashlib.sha256(pathlib.Path(a.frozen_c3).read_bytes()).hexdigest(),fit_queries=qids[:16],validation_queries=qids[16:],coefficients_refitted=False,changes=['dependent launch invalidates global L1; retains L2','one dependent load per resident warp, up to tested 8; not hardware MSHR limit'],assumptions=['cache capacities/replacement and effective service remain assumptions','visited/query cache interference not simulated','inter-CTA contention not simulated; no hardware outstanding-limit identification','diagnostic GPU stage target, not CPU E2E'],gate=pr['c_gate'])
(o/'frozen-model.json').write_text(json.dumps(frozen,indent=2));mh=hashlib.sha256((o/'frozen-model.json').read_bytes()).hexdigest()
table={ast.literal_eval(k):{int(n):v for n,v in values.items()} for k,values in npmodel['nonpayload_stage_table'].items()}
def compute(beam,stage,n):
 v=table[beam,stage];keys=sorted(v);return float(np.interp(n,keys,[v[k] for k in keys]))
def stages(d):
 yield False,[0,250000,500000,750000]
 for step in d['steps']:
  yield True,step['frontier']
  if step['new']:yield False,step['new']
# Micro validation (n and concurrency held out from calibration).
checks=[]
for v in rows:
 if v['split']!='validation' or v['treatment']=='store_only' or not v['n']:continue
 ids=mp['training_ids'][:v['n']] if v['treatment']!='same_row' else [mp['training_ids'][0]]*v['n'];engine=KernelEngine(cfg);stream=instructions(ids,warps=v['warps'])
 if v['treatment']!='evicted_scatter':
  for _ in range(3):
   engine.begin_kernel(v['warps']);engine.stage(stream);engine.end_kernel()
 engine.begin_kernel(v['warps']);estimate=engine.stage(stream)['ns'];engine.end_kernel();checks.append(dict(warps=v['warps'],n=v['n'],treatment=v['treatment'],predicted_ns=estimate,observed_ns=v['median_ns'],error=abs(estimate-v['median_ns'])/v['median_ns']))
(o/'micro-validation.json').write_text(json.dumps(checks,indent=2))
results=[];wall=time.perf_counter()
for beam in pr['custom_beams']:
 print('starting beam',beam,flush=True)
 for qi,qid in enumerate(qids):
  d=json.loads((r/f'B2-{beam}-{qid}.json').read_text());engine=KernelEngine(cfg)
  for _ in range(3):
   engine.begin_kernel(4)
   for adj,ids in stages(d):engine.stage(instructions(ids,adj))
   engine.end_kernel()
  payload=0.;counts={};engine.begin_kernel(4)
  for adj,ids in stages(d):
   v=engine.stage(instructions(ids,adj));payload+=v['ns']
   for k,n in v['stats'].items():counts[k]=max(counts.get(k,0),n) if k=='max_active' else counts.get(k,0)+n
  engine.end_kernel()
  nonpayload=npmodel['launch_reset_event_and_unassigned_ns'][str(beam)]+compute(beam,4,4)
  observed_payload=d['stage_ns'][0][3]
  for i,step in enumerate(d['steps']):
   nonpayload+=compute(beam,0,4 if i==0 else len(d['steps'][i-1]['beam']))+compute(beam,2,len(step['frontier'])*32)+compute(beam,4,len(step['new']))
   observed_payload+=d['stage_ns'][i+1][1]+(d['stage_ns'][i+1][3] if step['new'] else 0)
  predicted=payload+nonpayload;observed=d['diagnostic_gpu_ns'];results.append(dict(beam=beam,query=qid,split='fit' if qi<16 else 'validation',predicted_ns=predicted,observed_ns=observed,payload_ns=payload,observed_payload_ns=observed_payload,nonpayload_ns=nonpayload,relative_error=abs(predicted-observed)/observed,payload_error=abs(payload-observed_payload)/observed_payload,counts=counts))
groups=[]
for beam in pr['custom_beams']:
 rr=[v for v in results if v['beam']==beam and v['split']=='validation'];err=[v['relative_error'] for v in rr];med=float(np.median(err));p95=float(np.quantile(err,.95));groups.append(dict(beam=beam,median_error=med,p95_error=p95,numerical_gate_pass=med<=.10 and p95<=.20,payload_median_error=float(np.median([v['payload_error'] for v in rr]))))
(o/'records.json').write_text(json.dumps(results,indent=2));verdict=dict(overall_accepted=False,groups=groups,model_sha256=mh,micro_validation_median_error=float(np.median([v['error'] for v in checks])),blockers=frozen['assumptions'],simulator_wall_seconds=time.perf_counter()-wall,wall_is_hardware_latency=False)
(o/'verdict.json').write_text(json.dumps(verdict,indent=2));print(json.dumps(verdict,indent=2))

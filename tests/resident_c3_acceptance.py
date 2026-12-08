"""C3 acceptance requires completed independent GPU micro-calibration.
No ANN validation timing is used to fit payload service or bandwidth.
"""
import argparse,pathlib,json,hashlib,ast,sys,statistics,time
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'gpu'))
from payload_model import Config,Engine,instructions
p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--micro',required=True);p.add_argument('--nonpayload-model',required=True);p.add_argument('--out',required=True);a=p.parse_args()
r=pathlib.Path(a.input);micro=pathlib.Path(a.micro);o=pathlib.Path(a.out)
# Required measured input must exist before creating an output or verdict.
rows=json.loads((micro/'samples.json').read_text());mp=json.loads((micro/'protocol.json').read_text());pr=json.loads((r/'protocol.json').read_text());npmodel=json.loads(pathlib.Path(a.nonpayload_model).read_text());qids=pr['qids']
assert mp['complete'] and mp['checksum_checks']==880 and len(rows)==176
assert all(len(v['ns'])==5 and all(np.isfinite(ns) and ns>0 for ns in v['ns']) for v in rows)
assert qids[:16]==mp['training_query_ids']==npmodel['fit'] and qids[16:]==npmodel['validation'] and len(qids)==64
assert pr['calibration_indices']==list(range(16)) and pr['validation_indices']==list(range(16,64))
fit={(v['treatment'],v['n']):v['median_ns'] for v in rows if v['split']=='fit' and v['warps']==1}
def slope(treatment):
 ns=[16,32,64,128]
 return statistics.median((fit[treatment,b]-fit[treatment,a])/(4*(b-a)) for i,a in enumerate(ns) for b in ns[i+1:])
store=slope('store_only');services={k:slope(t)-store for k,t in [('l1','same_row'),('l2','warm_scatter'),('dram','evicted_scatter')]}
if store<0 or min(services.values())<=0:raise ValueError('micro decomposition nonpositive; do not silently clamp or fit ANN data')
clock=mp['device'].get('clockRate');assert clock and clock>0
cfg=Config(28*1024,int(mp['device']['l2CacheSize']),4,1e6/clock,store,fit['store_only',0],services['l1'],services['l2'],services['dram'])
o.mkdir(parents=True,exist_ok=False)
frozen=dict(schema='resident-c3-warp-v1',config=vars(cfg),calibration='one-warp microbenchmark slopes only; no bandwidth knob',fit_queries=qids[:16],validation_queries=qids[16:],source_hashes={str(micro/'samples.json'):hashlib.sha256((micro/'samples.json').read_bytes()).hexdigest(),str(a.nonpayload_model):hashlib.sha256(pathlib.Path(a.nonpayload_model).read_bytes()).hexdigest()},assumptions=['cache treatments do not prove L1/L2/DRAM hits without counters','32B sectors; fully associative LRU; 28KiB L1 hypothesis; queried L2 capacity','four outstanding warp loads; one dependent instruction per warp; fixed issue spacing from nominal clock','payload-only cache trace excludes visited/query/control interference','same-query three warmup payload replays; SM placement unknown','effective load service is micro load/store slope minus store-only slope, not isolated raw DRAM latency'],gate=pr['c_gate'])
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
 ids=mp['training_ids'][:v['n']] if v['treatment']!='same_row' else [mp['training_ids'][0]]*v['n'];engine=Engine(cfg);stream=instructions(ids,warps=v['warps'])
 if v['treatment']!='evicted_scatter':
  for _ in range(3):engine.stage(stream)
 estimate=engine.stage(stream)['ns'];checks.append(dict(warps=v['warps'],n=v['n'],treatment=v['treatment'],predicted_ns=estimate,observed_ns=v['median_ns'],error=abs(estimate-v['median_ns'])/v['median_ns']))
(o/'micro-validation.json').write_text(json.dumps(checks,indent=2))
results=[];wall=time.perf_counter()
for beam in pr['custom_beams']:
 for qi,qid in enumerate(qids):
  d=json.loads((r/f'B2-{beam}-{qid}.json').read_text());engine=Engine(cfg)
  for _ in range(3):
   for adj,ids in stages(d):engine.stage(instructions(ids,adj))
  payload=0.;counts={}
  for adj,ids in stages(d):
   v=engine.stage(instructions(ids,adj));payload+=v['ns']
   for k,n in v['stats'].items():counts[k]=max(counts.get(k,0),n) if k=='max_active' else counts.get(k,0)+n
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

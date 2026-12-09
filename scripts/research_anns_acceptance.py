# Versioned dispatcher: live-v1 uses addressed execution, v1 stays archival.
import sys as _sys, json as _json, pathlib as _pathlib
if '--protocol' in _sys.argv:
 _protocol=_json.loads(_pathlib.Path(_sys.argv[_sys.argv.index('--protocol')+1]).read_text())
 if _protocol.get('schema')=='anns-live-v1':
  from live_anns_acceptance import main as _main
  _main()
  raise SystemExit(0)
"""Unified research ANNS entry: immutable per-query costs + resource timeline.
Trace replay sharing scenarios, NOT calibrated GPU/HBM/HBF predictions.
"""
import argparse,pathlib,json,hashlib,sys,math,statistics,time
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'gpu'))
from payload_model import Config
from anns_costs import job_from_trace
from anns_timeline import simulate
p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--frozen-c3',required=True);p.add_argument('--nonpayload-model',required=True);p.add_argument('--c4-records',required=True);p.add_argument('--protocol',required=True);p.add_argument('--out',required=True);a=p.parse_args()
r=pathlib.Path(a.input);out=pathlib.Path(a.out);protocol=json.loads(pathlib.Path(a.protocol).read_text());pr=json.loads((r/'protocol.json').read_text());model=json.loads(pathlib.Path(a.frozen_c3).read_text());npmodel=json.loads(pathlib.Path(a.nonpayload_model).read_text());old=json.loads(pathlib.Path(a.c4_records).read_text());cfg=Config(**model['config'])
assert pr['qids'][:16]==model['fit_queries']==npmodel['fit'] and pr['qids'][16:]==model['validation_queries']==npmodel['validation']
assert protocol['physical_outstanding_sector_capacity'] is None and not protocol['parameter_refitting']
out.mkdir(parents=True,exist_ok=False)
h=lambda f:hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()
manifest={f:h(f) for f in [a.protocol,a.frozen_c3,a.nonpayload_model,a.c4_records,str(r/'protocol.json')]};manifest['trace_inputs']={f.name:h(f) for f in sorted(r.glob('B2-*.json'))}
(out/'input-manifest.json').write_text(json.dumps(manifest,indent=2))
reference={(v['beam'],v['query']):v for v in old};records=[];scenarios=[];started=time.perf_counter()
for beam in pr['custom_beams']:
 print('beam',beam,flush=True);jobs=[]
 for i,qid in enumerate(pr['qids']):
  d=json.loads((r/f'B2-{beam}-{qid}.json').read_text());j=job_from_trace(d,cfg,npmodel,beam,i);single=simulate([j],resident_ctas=1,sharing='processor_sharing');previous=reference[beam,qid]
  assert math.isclose(single['makespan_ns'],previous['predicted_ns'],rel_tol=1e-9)
  expected=single['service_work_ns'];assert math.isclose(expected['payload_inclusive'],previous['payload_ns'],rel_tol=1e-9);assert math.isclose(expected['compute']+expected['launch_residual'],previous['nonpayload_ns'],rel_tol=1e-9)
  records.append(dict(beam=beam,query=qid,split=previous['split'],predicted_ns=single['makespan_ns'],observed_ns=previous['observed_ns'],relative_error=previous['relative_error'],charges=expected))
  if i>=16:jobs.append(j)
  with (out/'jobs.jsonl').open('a') as f:f.write(json.dumps(dict(beam=beam,query=qid,job=j))+'\n')
 # Paired first-four validation queries; exact same costs/arrivals/SM mapping.
 # Cache histories are fixed per query: explicit scenario assumption.
 for sharing in protocol['sharing_scenarios']:
  for cap in [1,2,4]:
   for sms in [1,2]:
    pair=[dict(j,sm=k%sms) for k,j in enumerate(jobs[:4])];result=simulate(pair,resident_ctas=cap,sharing=sharing)
    name=f'beam{beam}-{sharing}-cta{cap}-sm{sms}.json';(out/name).write_text(json.dumps(result,indent=2));scenarios.append(dict(beam=beam,sharing=sharing,ctas=cap,sms=sms,makespan_ns=result['makespan_ns'],hardware_accepted=False))
(out/'records.json').write_text(json.dumps(records,indent=2));(out/'scenarios.json').write_text(json.dumps(scenarios,indent=2))
verdict=dict(single_CTA_C4_regression=True,unique_cost_accounting=True,physical_outstanding_sector_capacity=None,scenario_replay_completed=True,hardware_accepted=False,HBM_HBF_performance_conclusions=False,cache_interference_predicted=False,trace_count=len(records),scenario_count=len(scenarios),wall_seconds=time.perf_counter()-started,wall_is_hardware_latency=False)
(out/'verdict.json').write_text(json.dumps(verdict,indent=2));print(json.dumps(verdict,indent=2))

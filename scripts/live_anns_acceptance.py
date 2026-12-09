"""Live backend of the unified ANNS entry. Raw addressed payload, no pre-timing."""
import argparse,pathlib,json,hashlib,sys,time,copy
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'gpu'))
from anns_costs import addressed_job
from anns_live import LiveEngine
from payload_model import Config

def main():
 p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--frozen-c3',required=True);p.add_argument('--nonpayload-model',required=True);p.add_argument('--c4-records',required=True);p.add_argument('--protocol',required=True);p.add_argument('--out',required=True);a=p.parse_args()
 r=pathlib.Path(a.input);out=pathlib.Path(a.out);protocol=json.loads(pathlib.Path(a.protocol).read_text());pr=json.loads((r/'protocol.json').read_text());frozen=json.loads(pathlib.Path(a.frozen_c3).read_text());npmodel=json.loads(pathlib.Path(a.nonpayload_model).read_text());old={(v['beam'],v['query']):v for v in json.loads(pathlib.Path(a.c4_records).read_text())}
 assert protocol['schema']=='anns-live-v1' and pr['graph_sha256']==protocol['ANNS']['graph_sha256'];assert pr['qids'][:16]==frozen['fit_queries']==npmodel['fit'] and pr['qids'][16:]==frozen['validation_queries']==npmodel['validation'];assert hashlib.sha256(pathlib.Path(a.frozen_c3).read_bytes()).hexdigest()==protocol['calibration_source_sha256']
 out.mkdir(parents=True,exist_ok=False);cfg=Config(**frozen['config']);h=lambda f:hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest();(out/'manifest.json').write_text(json.dumps({f:h(f) for f in [a.protocol,a.frozen_c3,a.nonpayload_model,a.c4_records,str(r/'protocol.json'),str(pathlib.Path(__file__).resolve().parents[1]/'gpu/anns_live.py'),str(pathlib.Path(__file__).resolve().parents[1]/'gpu/anns_costs.py')]},indent=2));records=[];batches=[];start=time.perf_counter()
 for beam in pr['custom_beams']:
  print('beam',beam,flush=True);jobs=[]
  for i,qid in enumerate(pr['qids']):
   d=json.loads((r/f'B2-{beam}-{qid}.json').read_text());job=addressed_job(d,npmodel,beam,i);engine=LiveEngine(cfg)
   for _ in range(3):engine.run([job])
   result=engine.run([job]);obs=old[beam,qid]['observed_ns'];records.append(dict(beam=beam,query=qid,split='fit' if i<16 else 'validation',predicted_ns=result['makespan_ns'],observed_ns=obs,relative_error=abs(result['makespan_ns']-obs)/obs,legacy_prediction_ns=old[beam,qid]['predicted_ns'],stats=result['stats']))
   if i>=16:jobs.append(job)
  for n in [2,4]:
   for sms,admission in [(1,1),(1,4),(2,1)]:
    group=[dict(j,sm=i%sms) for i,j in enumerate(jobs[:n])];engine=LiveEngine(cfg)
    for _ in range(3):engine.run(group,resident_ctas_per_sm=admission)
    result=engine.run(group,resident_ctas_per_sm=admission);result['beam']=beam;result['ctas']=n;result['sms']=sms;result['admission']=admission
    result['placement_boundary']='1 CTA/SM matches 66KiB B2 occupancy; admission=4 is synthetic state stress, NOT feasible B2 hardware'
    (out/f'batch-{beam}-{n}-{sms}-{admission}.json').write_text(json.dumps(result,indent=2));batches.append({k:result[k] for k in ['beam','ctas','sms','admission','makespan_ns','stats']})
  (out/'records.json').write_text(json.dumps(records,indent=2))
 groups=[]
 for beam in pr['custom_beams']:
  errors=[v['relative_error'] for v in records if v['beam']==beam and v['split']=='validation'];med=float(np.median(errors));p95=float(np.quantile(errors,.95));groups.append(dict(beam=beam,median_error=med,p95_error=p95,pass_gate=med<=.1 and p95<=.2))
 (out/'batches.json').write_text(json.dumps(batches,indent=2));verdict=dict(addressed_payload_main_path=True,cache_state_coupled_during_execution=True,frozen_per_query_payload_times=False,groups=groups,physical_outstanding_sector_capacity=None,shared_L2_bandwidth=None,hardware_accepted=False,HBM_HBF_performance_conclusions=False,blockers=['shared L2 throughput uncalibrated','per-SM issue/compute queues need blind timing acceptance','nonpayload cache traffic omitted'],simulator_wall_seconds=time.perf_counter()-start);(out/'verdict.json').write_text(json.dumps(verdict,indent=2));print(json.dumps(verdict,indent=2))
if __name__=='__main__':main()

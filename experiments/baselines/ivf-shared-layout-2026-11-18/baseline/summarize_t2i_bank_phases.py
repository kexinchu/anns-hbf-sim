"""Same-query native producer plus model stage accounting; not end-to-end."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import socket
assert socket.gethostname().startswith('cloudsys01')
from pathlib import Path
import numpy as np,json,hashlib
r=Path('/home/kec23008/ivf-shared-layout-2026-11-18/t2i');report={'host':socket.gethostname(),'scope':'Same independent test queries; measured native GPU producer plus modeled cold full-page HBF service. Serial two-phase estimate excludes raw refinement, controller/map-lookup runtime and overlap; NOT measured end-to-end. Native producer already includes host-query/ID roundtrip; no PCIe cost added.','producer_aggregation':'median across three repetitions of mean_batch_us, not median query latency','model':'all batch candidates ready together;256banks16channels,tR2.72us,24000B/us/channel,2slots,32outstanding/channel;800Brawrecords packed5/page;cross-query page coalescing','rows':[]}
for op in ['p256_r1024','p128_r2048']:
 profile=json.loads((r/f'gpu_t2i_test_{op}_profile.json').read_text())
 for batch in [1,32,128]:
  records={}
  for name in ['recursive_geometry','query_metric','recursive_geometry_trainedbank','query_metric_trainedbank']:
   folder='batch_replay_banks' if name.endswith('trainedbank') else 'batch_replay'
   records[name]=json.loads((r/folder/f'{op}_b{batch}_{name}.json').read_text())
  first=records['recursive_geometry'];candidate_sha=first['candidate_sha256']
  for name,z in records.items():
   assert z['candidate_sha256']==candidate_sha and z['batch']==batch and z['shape']==first['shape'] and z['semantics']==first['semantics']
  for family in ['recursive_geometry','query_metric']:
   base=records[family];mapped=records[family+'_trainedbank']
   assert len(base['rows'])==len(mapped['rows'])
   for left,right in zip(base['rows'],mapped['rows']):
    assert left['start']==right['start'] and left['senses']==right['senses'] and left['bytes']==right['bytes'] and left['uncoalesced_pages']==right['uncoalesced_pages']
  times={name:z['means']['service_us'] for name,z in records.items()}
  samples=[z['mean_batch_us'] for z in profile['rows'] if z['batch']==batch];assert len(samples)==3
  producer=float(np.median(samples));g0=times['recursive_geometry'];g1=times['recursive_geometry_trainedbank'];m0=times['query_metric'];m1=times['query_metric_trainedbank']
  def contrast(left,right):
   before=times[left];after=times[right];delta=np.array([a['service_us']-b['service_us'] for a,b in zip(records[left]['rows'],records[right]['rows'])])
   return {'model_saved_us_per_batch':before-after,'model_saved_us_per_query':(before-after)/batch,'model_stage_savings_pct':100*(before-after)/before,'conditional_serial_phase_savings_pct':100*(before-after)/(producer+before),'batch_deltas_min_median_max_us':[float(delta.min()),float(np.median(delta)),float(delta.max())]}
  stronger_geometry=min(['recursive_geometry','recursive_geometry_trainedbank'],key=lambda name:times[name])
  report['rows'].append({'op':op,'batch':batch,'batches':len(first['rows']),'candidate_sha256':candidate_sha,'native_producer_repeat_mean_batch_us':samples,'native_producer_median_mean_batch_us':producer,'model_stage_us':times,'conditional_serial_two_phase_us':{name:producer+t for name,t in times.items()},'coalesced_senses':{name:z['means']['senses'] for name,z in records.items()},'bank_gain_on_geometry':contrast('recursive_geometry','recursive_geometry_trainedbank'),'bank_gain_on_query_metric':contrast('query_metric','query_metric_trainedbank'),'incremental_packing_over_fixed_trained_bank_baseline':contrast('recursive_geometry_trainedbank','query_metric_trainedbank'),'total_package_over_striped_geometry':contrast('recursive_geometry','query_metric_trainedbank'),'stronger_observed_geometry_control':stronger_geometry,'conservative_comparison_to_stronger_observed_geometry':contrast(stronger_geometry,'query_metric_trainedbank'),'comparison_note':'Stronger observed geometry is a conservative reference, not a new test-selected deployment policy. Frozen bank choices are unchanged.'})
(r/'conditional_phase_bank_summary.json').write_text(json.dumps(report,indent=2))
for z in report['rows']:
 print(json.dumps({'op':z['op'],'batch':z['batch'],'producer_us':z['native_producer_median_mean_batch_us'],'stages':z['model_stage_us'],'bank_geometry_us':z['bank_gain_on_geometry']['model_saved_us_per_batch'],'incremental_packing_us':z['incremental_packing_over_fixed_trained_bank_baseline']['model_saved_us_per_batch'],'incremental_conditional_pct':z['incremental_packing_over_fixed_trained_bank_baseline']['conditional_serial_phase_savings_pct'],'conservative_conditional_pct':z['conservative_comparison_to_stronger_observed_geometry']['conditional_serial_phase_savings_pct'],'total_conditional_pct':z['total_package_over_striped_geometry']['conditional_serial_phase_savings_pct']}),flush=True)

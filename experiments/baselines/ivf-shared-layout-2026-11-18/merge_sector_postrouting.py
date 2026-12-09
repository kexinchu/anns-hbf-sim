"""Bind completed components only. Remote CPU accounting, no GPU or new experiment."""
import socket,json,hashlib
from pathlib import Path
import numpy as np
assert socket.gethostname()=='kexin-server'
ROOT=Path('/home/kexin/ivf-shared-layout-2026-11-18')
G=ROOT/'resident8/sector_raw_hierarchical_interface2_v1';M=ROOT/'resident8/sector_response_fixed2q_v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
g=json.loads((G/'results.json').read_text());manifest=json.loads((M/'manifest.json').read_text());assert g['complete']
assert g['config']['qids']==manifest['queries']==[1793,111] and len(g['rows'])==12
for p,h in manifest['files'].items():assert sha(ROOT/p)==h,p
for p,h in manifest['parameters'].items():assert sha(M/p)==h,p
models=[];bindings={};inputhashes={str(G/'results.json'):sha(G/'results.json'),str(M/'manifest.json'):sha(M/'manifest.json')}
for fn in ['optimistic_results.json','issue16_sensitivity_results.json']:
 p=M/fn;x=json.loads(p.read_text());inputhashes[str(p)]=sha(p)
 assert x['model_sha256']==manifest['files']['sector_response_model.py']
 for row in x['rows']:
  q=row['qid'];ref=ROOT/f'resident8/device_descriptor_interface2_v1/q{q}_startup.npz'
  assert row['descriptor_sha256']==sha(ref)
  p=row['parameters'];assert p['ingress_capacity_bytes']==65536 and p['rx_location']=='assumed_endpoint_sram'
  assert p['final_sector_capacity_bytes']==3840000
  models.append(row)
assert len(models)==8
rows=[];seen=set()
for r in g['rows']:
 q,k,algo=r['qid'],r['repeat'],r['algorithm'];assert algo in ['single','hierarchical'] and k in [0,1,2]
 assert (q,k,algo) not in seen;seen.add((q,k,algo))
 assert r['all_descriptor_guards_pass'] and r['exact_all_R_keys_pass'] and r['exact_top10_originalID_tie_pass']
 actual=G/f'q{q}_pass{k}.npz';ref=ROOT/f'resident8/device_descriptor_interface2_v1/q{q}_startup.npz'
 with np.load(actual) as a,np.load(ref) as b:
  assert set(a.files)==set(b.files)
  for name in a.files:assert a[name].dtype==b[name].dtype and np.array_equal(a[name],b[name]),(q,k,name)
  hashes={name:hashlib.sha256(a[name].tobytes()).hexdigest() for name in a.files}
  assert hashlib.sha256(np.sort(a['positions']).tobytes()).hexdigest()==r['positions_sha256']
  assert len(a['pages'])==r['page_count'] and len(a['sector_addresses'])==r['sector_count']
 bindings[f'{q}_{k}']=dict(actual_npz_sha256=sha(actual),model_descriptor_npz_sha256=sha(ref),all_arrays_exact_equal=True,array_hashes=hashes)
 for model in [m for m in models if m['qid']==q]:
  assert model['pages']==r['page_count'] and model['sector_beats']==r['sector_count']
  assert model['payload_bytes']==r['sector_payload_bytes']==r['fixture_payload_bytes']
  response=model['final_sector_ready_us'];p=model['parameters']
  rows.append(dict(qid=q,repeat=k,algorithm=algo,model=f"{p['mode']}_gap{p['command_interval_us']}",charged_prefix_wall_us=r['wall_ms']*1000,consumer_wall_us=r['consumer_wall_ms']*1000,modeled_final_sector_ready_us=response,conditional_serial_postrouting_wall_us=(r['wall_ms']+r['consumer_wall_ms'])*1000+response,charged_prefix_cuda_interval_us=r['total_cuda_interval_ms']*1000,consumer_cuda_interval_us=r['consumer_cuda_interval_ms']*1000,conditional_serial_postrouting_cuda_interval_us=(r['total_cuda_interval_ms']+r['consumer_cuda_interval_ms'])*1000+response,fixture_seconds_excluded=r['fixture_seconds_excluded'],additional_assumed_endpoint_sram_bytes=65536,final_sector_store_capacity_bytes=3840000))
assert len(rows)==48
summary=[]
for q in [1793,111]:
 for algo in ['single','hierarchical']:
  for mode in sorted({r['model'] for r in rows}):
   rr=[r for r in rows if r['qid']==q and r['algorithm']==algo and r['model']==mode];assert len(rr)==3
   summary.append(dict(qid=q,algorithm=algo,model=mode,wall_perpass_us=[r['conditional_serial_postrouting_wall_us'] for r in sorted(rr,key=lambda r:r['repeat'])],wall_mean_us=float(np.mean([r['conditional_serial_postrouting_wall_us'] for r in rr])),wall_median_us=float(np.median([r['conditional_serial_postrouting_wall_us'] for r in rr]))))
out=ROOT/'resident8/sector_conditional_postrouting_merge_v1';out.mkdir(exist_ok=False)
(out/'all_passes.json').write_text(json.dumps(rows,indent=2));(out/'bindings.json').write_text(json.dumps(bindings,indent=2))
result=dict(complete=True,scope='Conditional SERIAL POST-ROUTING completion, not measured E2E: each actual pass charged producer+descriptor wall prefix plus frozen modeled final-sector-ready plus same-pass measured raw consumer. Fixture transfer is replaced ONLY by assumed response model. Excludes actual coarse routing and physical issuer/response implementation; assumes extra64KiB endpoint SRAM, retained3.84MB sector capacity, and model rates/capabilities. No overlap claim, policy tuning, new quality qualification or win claim. Event interval accounting is separate and includes host dispatch gaps. Startup excluded; all3 measured passes preserved; no sum of independent medians.',source_sha256=sha(__file__),input_hashes=inputhashes,all_descriptor_arrays_equal=True,binding_count=len(bindings),rows=summary)
(out/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

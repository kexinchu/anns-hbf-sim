from pathlib import Path
import csv,json,hashlib,socket
import numpy as np
assert socket.gethostname().startswith('cloudsys')
R=Path(__file__).resolve().parent;D=R/'multiquery';I=R/'gpu_measurements/inputs';rows=list(csv.DictReader(open(D/'persistent_fused_times.csv')));groups={}
for z in rows:
 if int(z['query'])>=4:groups.setdefault(int(z['count']),[]).append(z)
points={0:0.};stats={}
for n,zs in groups.items():
 stage=np.array([float(z['stage_us']) for z in zs]);span=np.array([float(z['query_span_us'])/128 for z in zs if int(z['wave'])==0]);event=np.array([float(z['event_us'])/128 for z in zs if int(z['wave'])==0]);value=max(float(stage.mean()),float(span.mean()));points[n]=value;stats[str(n)]={'stage_mean_us':float(stage.mean()),'stage_p95_us':float(np.quantile(stage,.95)),'span_us_perwave':float(span.mean()),'launch_event_us_amortized':float(event.mean()),'charged_us':value}
keys=sorted(points);curve={str(n):float(np.interp(n,keys,[points[k] for k in keys])) for n in range(33)}
src=np.fromfile(I/'compact_raw16.bin',np.float32).reshape(-1,128);q=np.fromfile(I/'queries.bin',np.float32).reshape(-1,128);out=np.fromfile(D/'persistent_fused_output.bin',np.float32).reshape(128,32);err=0.
for w in range(128):
 slots=((255*128+w)*1009+np.arange(32)*7919)%len(src);truth=((src[slots]-q[255])**2).sum(axis=1);err=max(err,float(np.max(np.abs(truth-out[w]))))
assert err==0,err
p=json.loads((D/'shared_gpu_service_profile.json').read_text());staging=json.loads((D/'staging_gpu_service_profile.json').read_text());legacy=json.loads((R/'gpu_candidate_no_gate_profile.json').read_text());p['services']['exact']=dict(staging['services']['copy_exact'],count_domain='fixed32 gather+stagingwrite+exact128D vectors perquery',includes_staging_copy=True)
p['persistent']={'prep_us':legacy['models']['pq8t']['prep_us'],'score_us':legacy['models']['pq8t']['score_select_us_perwave_by_k']['2'],'exact_cost_by_count':curve,'exact_sample_points':{str(k):v for k,v in points.items()},'exact_measurement_stats':stats,'scope':'Conditional single shared persistent FIFO execution lane. Exact includes compactcache gather+16KiBmax staging write+128Ddistance, device span with loop bookkeeping. No stage-dispatch cost; integration not implemented online. Prep and score retained actually measured native values. Intermediate count curves interpolate between measured1/2/4/8/12/16/24/32, zero count skipped.','parity_max_abs_error':err,'warmup_queries_excluded':4}
p['persistent_exact_cost_by_count']=curve
p['source_retention']={'common_reserved_bytes':4194304,'max_active_queries':32,'max_pages_per_wave':32,'page_bytes':4096,'max_referenced_page_allocations':1024,'requires':'retain physical allocation versions until owningqueries fusedexactcompletion; logicalLRUeviction removes cache lookup eligibility but defers free; no copy into thispool. A reread samephysicalpage creates a newallocation version if oldevicted version remains referenced. Allpolicies pay reservation.','additional_per_query_stage_bytes':16384}
p['status']='FROZEN_SHARED_GPU_DISPATCH_FUSED_AND_PERSISTENT_FUSED';p['case_costs']={'primary':'dispatch_microbatch_max32: prep/score measured complete dispatchbatch services; exact measured complete fusedgather+copy+exact dispatchbatch. No second exact/copy charge.','sensitivity':'persistent_serial_lane1: persistent.prep_us, persistent.score_us, persistent.exact_cost_by_count, one shared FIFO lane; not eachquery independent and not an observed online deployment.'};p['component_profile_hashes']={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in [D/'shared_gpu_service_profile.json',D/'staging_gpu_service_profile.json',R/'gpu_candidate_no_gate_profile.json',R/'persistent_fused_benchmark.cu',D/'persistent_fused_times.csv']}
(D/'shared_gpu_final_profile.json').write_text(json.dumps(p,indent=2));print('PERSISTENT',p['persistent']['prep_us'],p['persistent']['score_us'],p['persistent']['exact_sample_points']);print('DISPATCH_EXACT',p['services']['exact']['duration_us_by_batch']);print('SHA256',hashlib.sha256((D/'shared_gpu_final_profile.json').read_bytes()).hexdigest())

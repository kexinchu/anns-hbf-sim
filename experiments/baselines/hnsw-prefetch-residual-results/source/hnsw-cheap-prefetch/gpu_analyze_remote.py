"""Remote-only analysis of GPU1 primitive timings; freezes validation costs."""
from pathlib import Path
import csv,json,hashlib,platform
import numpy as np
R=Path(__file__).resolve().parent;G=R/'gpu_measurements';I=G/'inputs'
header=np.fromfile(I/'header.bin',np.int32);nq,nw=map(int,header[:2]);qoff=np.fromfile(I/'qoff.bin',np.int32);waves=nw/nq

def read_rows(name):
 with open(G/name) as f:return list(csv.DictReader(f))
def stats(a):
 a=np.asarray(a,float);return {'mean':float(a.mean()),'median':float(np.median(a)),'p95':float(np.quantile(a,.95)),'p99':float(np.quantile(a,.99)),'max':float(a.max())}
query={};stage={};launch={}
for z in read_rows('gpu_query_times.csv'):query.setdefault((z['model'],z['mode']),[]).append(z)
for z in read_rows('gpu_wave_times.csv'):stage.setdefault((z['model'],z['mode']),[]).append(z)
for z in read_rows('gpu_launch_times.csv'):launch.setdefault(z['model'],[]).append(z)
def repeat_arrays(rows,key,n,warm=True):
 a=np.full((3 if warm else 1,n),np.nan)
 for z in rows:a[int(z['rep']),int(z['query'] if 'query' in z else z['wave'])]=float(z[key])
 assert np.isfinite(a).all(),(key,a.shape,np.isfinite(a).sum());return np.median(a,axis=0)
result={'scope':'remote NVIDIA RTX A6000 GPU1 only, GDDR6 not HBM; sequential single-query actual validation traces, full1M code arrays resident','measurement':'CUDA12.9 -O3 --use_fast_math sm86; allvisible surrogate scoring and stable top4; c/t exactknownqueue reuse; inline loop uses preloaded trace only as timing fixture, not implemented online HNSW/HBF integration','queries':nq,'waves':nw,'gpu0':'busy and untouched; other GPU concurrent workload can affect host launch timing','timer':'PTX %globaltimer nanosecond counter on sm86, crosschecked against CUDAevent/queryspan; target-specific, not portable frequency inference','models':{},'exact':{},'graph':{},'source_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [R/'gpu_native_score.cu',R/'gpu_prepare_inputs_remote.py',I/'manifest.json']}}
profile={'status':'FROZEN_REMOTE_GPU_VALIDATION','scope':result['scope'],'implementation':result['measurement'],'timing_boundary':'prep_us is one standalone per-query prep kernel CUDAevent including dispatch; score_select_us_perwave is persistent-loop inline-equivalent device-span/waves (conditional integration), not independent kernel launch; launch profile separately reported','models':{},'graph_us_by_parent_count':{},'cold_graph_us_by_parent_count':{},'measured_source_hashes':result['source_hashes'],'test_inputs_used':False}
for name in sorted(set(k[0] for k in query)):
 item={}
 for mode in ['warm','cold']:
  qr=query[(name,mode)];sr=stage[(name,mode)];warm=mode=='warm'
  prep=repeat_arrays(qr,'prep_event_us',nq,warm);event=repeat_arrays(qr,'loop_event_us',nq,warm);wall=repeat_arrays(qr,'host_wall_us',nq,warm);span=repeat_arrays(qr,'device_span_us',nq,warm);ss=repeat_arrays(sr,'inline_score_us',nw,warm)
  item[mode]={'prep_event_us':stats(prep),'query_loop_event_us':stats(event),'query_host_wall_us':stats(wall),'query_device_span_us':stats(span),'inline_score_us':stats(ss),'effective_inline_us_perwave':max(float(ss.mean()),float(span.mean()/waves))}
  np.savez_compressed(G/f'gpu_{name}_{mode}.npz',prep_us=prep,stage_us=ss,query_device_span_us=span,query_offsets=qoff,query_loop_event_us=event,query_host_wall_us=wall)
 item['separate_frontier_launch']={'queries':32,'event_us':stats([float(z['event_us']) for z in launch[name]]),'host_wall_us':stats([float(z['host_wall_us']) for z in launch[name]])}
 if name.startswith(('exact','compact')):result['exact'][name]=item
 else:
  result['models'][name]=item
  profile['models'][name]={'prep_us':item['warm']['prep_event_us']['mean'],'score_select_us_perwave':item['warm']['effective_inline_us_perwave'],'cold_prep_us':item['cold']['prep_event_us']['mean'],'cold_score_select_us_perwave':item['cold']['effective_inline_us_perwave'],'launch_event_us_perwave':item['separate_frontier_launch']['event_us']['mean'],'launch_host_wall_us_perwave':item['separate_frontier_launch']['host_wall_us']['mean'],'prep_event_p95_us':item['warm']['prep_event_us']['p95'],'inline_stage_p95_us':item['warm']['inline_score_us']['p95']}
# Compact resident arrays (upper common + 8/16/32MiB rawcache) determine primary
# exactbaseline costs; sparse512MBfixture is diagnostic only.
observations=[]
for name in result['exact']:
 if not name.startswith('compact'):continue
 mib=int(name[7:]);counts=np.fromfile(I/f'compact_counts{mib}.bin',np.int32)
 warm=np.load(G/f'gpu_{name}_warm.npz')['stage_us'];cold=np.load(G/f'gpu_{name}_cold.npz')['stage_us']
 observations.extend(zip(counts.tolist(),warm.tolist(),cold.tolist()))
o=np.asarray(observations);by_count={}
for n in np.unique(o[:,0]).astype(int):
 z=o[o[:,0]==n];by_count[str(n)]={'warm_mean_us':float(z[:,1].mean()),'cold_mean_us':float(z[:,2].mean()),'samples':len(z)}
ns=np.array([int(n) for n in by_count]);x=np.c_[np.ones(len(ns)),ns]
wf=np.linalg.lstsq(x,np.array([by_count[str(n)]['warm_mean_us'] for n in ns]),rcond=None)[0];cf=np.linalg.lstsq(x,np.array([by_count[str(n)]['cold_mean_us'] for n in ns]),rcond=None)[0]
profile['exact_cache']={'warm_intercept_us':float(max(0,wf[0])),'warm_per_vector_us':float(max(0,wf[1])),'cold_intercept_us':float(max(0,cf[0])),'cold_per_vector_us':float(max(0,cf[1])),'warm_by_count_us':{k:v['warm_mean_us'] for k,v in by_count.items()},'cold_by_count_us':{k:v['cold_mean_us'] for k,v in by_count.items()},'scope':'compact resident arrays with actual rank/upper/cache-directory lookup and warp-per-vector128D reduction, stable merge/top4. Use only runtime-legal residentfrontier nodes; count0 can skip if residency already known from common demand lookup. Not sparse512MB sole baseline.'}
result['compact_exact_by_count']=by_count
if (G/'gpu_graph_times.csv').exists():
 groups={}
 for z in read_rows('gpu_graph_times.csv'):groups.setdefault((z['source'],z['k'],z['mode']),[]).append(z)
 for (source,k,mode),rows in groups.items():
  ss=repeat_arrays(rows,'inline_graph_us',nw,mode=='warm');key=f'{source}_k{k}_{mode}';result['graph'][key]={'stage_us':stats(ss),'scope':'actual graph32-row loads + shared visited/upper filtering + unordered shared hash-page dedup; no bank-admission sorting or fullcontroller'}
  if source=='ordinary':profile['graph_us_by_parent_count' if mode=='warm' else 'cold_graph_us_by_parent_count'][k]=float(ss.mean())
# Stable top4 parity against remote reference score archives, all validation.
ids=np.fromfile(I/'ids.bin',np.int32).reshape(nw,40);counts=np.fromfile(I/'counts.bin',np.int32);qn=np.fromfile(I/'qn.bin',np.int32);parity={}
for name in result['models']:
 ref=np.load(R/f'validation_{name}_scores.npz');qvals=ref['queue_scores'];fvals=ref['frontier_scores'];qo=ref['queue_offsets'];fo=ref['frontier_offsets'];pred=np.fromfile(G/f'gpu_predictions_{name}.bin',np.int32).reshape(nw,4);bad=[]
 for w in range(nw):
  qs=qvals[qo[w]:qo[w+1]];fs=fvals[fo[w]:fo[w+1]];sc=np.r_[qs,fs];expected=ids[w,:counts[w]][np.argsort(sc,kind='stable')][:4]
  if not np.array_equal(expected,pred[w,:len(expected)]):bad.append(w)
 parity[name]={'waves':nw,'top4_stable_order_mismatches':len(bad),'indices':bad}
result['score_parity']=parity
(G/'gpu_summary.json').write_text(json.dumps(result,indent=2));(R/'gpu_cost_profile_frozen.json').write_text(json.dumps(profile,indent=2))
print(json.dumps({'models':profile['models'],'exact_cache':{k:v for k,v in profile['exact_cache'].items() if 'by_count' not in k},'parity':{k:v['top4_stable_order_mismatches'] for k,v in parity.items()}},indent=2))

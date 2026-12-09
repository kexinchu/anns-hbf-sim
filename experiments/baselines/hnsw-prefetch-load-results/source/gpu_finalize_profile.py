from pathlib import Path
import csv,json,hashlib
import numpy as np
R=Path(__file__).resolve().parent;G=R/'gpu_measurements';I=G/'inputs';p=json.loads((R/'gpu_cost_profile_warp_frozen.json').read_text());old=json.loads((R/'gpu_cost_profile_frozen.json').read_text())
for name,m in p['models'].items():
 for prefix in ['', 'cold_']:
  m[prefix+'fused_prep_us']=m[prefix+'prep_us'];m[prefix+'standalone_prep_us']=old['models'][name][prefix+'prep_us'];m[prefix+'prep_us']=min(m[prefix+'prep_us'],old['models'][name][prefix+'prep_us'])
rows=list(csv.DictReader(open(G/'compact_warp/gpu_wave_times.csv')));measurements={}
for name in ['compact0','compact8','compact16','compact32']:
 cc=np.fromfile(I/f'compact_counts{name[7:]}.bin',np.int32)
 for mode in ['warm','cold']:
  a=np.zeros((3 if mode=='warm' else 1,len(cc)))
  for z in rows:
   if z['model']==name and z['mode']==mode:a[int(z['rep']),int(z['wave'])]=float(z['inline_score_us'])
  ts=np.median(a,axis=0)
  for n,t in zip(cc,ts):measurements.setdefault((mode,int(n)),[]).append(t)
for mode in ['warm','cold']:
 by={str(n):float(np.mean(v)) for (md,n),v in measurements.items() if md==mode};p['exact_cache'][mode+'_by_count_us']=by
 ns=np.array([int(n) for n in by]);fit=np.linalg.lstsq(np.c_[np.ones(len(ns)),ns],np.array(list(by.values())),rcond=None)[0];p['exact_cache'][mode+'_intercept_us']=max(0,float(fit[0]));p['exact_cache'][mode+'_per_vector_us']=max(0,float(fit[1]))
p['exact_cache']['scope']='Optimized warp-per-vector exact128D compact residentcache gather with charged rank/upper/cache lookup, then stable frontier warp top1 and knownqueue0 compare. Common upper + 0/8/16/32MiB pinned arrays.'
p['timing_boundary']='prep uses faster measured fused CTA device span or standalone parallel kernel CUDAevent incl dispatch, paid once per active query. Scorer is conditional persistent integration device span; independent frontier launch measured separately. Not deployed HNSW end-to-end.'
p['measured_source_hashes']['gpu_compact_warp.cu']=hashlib.sha256((R/'gpu_compact_warp.cu').read_bytes()).hexdigest()
(R/'gpu_cost_profile_optimized_frozen.json').write_text(json.dumps(p,indent=2));print(hashlib.sha256((R/'gpu_cost_profile_optimized_frozen.json').read_bytes()).hexdigest());print('exact',p['exact_cache']);print('prep',{n:m['prep_us'] for n,m in p['models'].items()})

"""Exact native-candidate correction of independent per-query replay; validation only."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import socket
assert socket.gethostname().startswith('cloudsys01')
from pathlib import Path
import numpy as np,json
from legacy_simulate import simulate
r=Path('/home/kec23008/ivf-shared-layout-2026-11-18/t2i')
for op,trace,native in [('p256r1024','validation_p256_r1024_trace.npz','gpu_t2i_p256_r1024_b1_candidates.npz'),('p128r2048','validation_trace.npz','gpu_t2i_p128_r2048_b128_candidates.npz')]:
 cpu=np.load(r/trace)['ids'];gpu=np.load(r/native)['ids'];assert cpu.shape==gpu.shape
 changed=np.flatnonzero(np.any(np.sort(cpu,axis=1)!=np.sort(gpu,axis=1),axis=1))
 report=json.loads((r/f'bank_validation_{op}.json').read_text());cached=np.load(r/f'bank_validation_{op}.npz');arrays={k:cached[k].copy() for k in cached.files}
 for name,entry in report['results'].items():
  mapping=np.load(r/'bank_validation_layouts'/f'{name}.npy',mmap_mode='r')
  for qi in changed:
   pg,cnt=np.unique(mapping[gpu[qi]],return_counts=True);arrays[name+'_pages'][qi]=len(pg);arrays[name+'_max_bank_pages'][qi]=np.bincount(pg%256,minlength=256).max()
   req={int(p):int(c)*800 for p,c in zip(pg,cnt)}
   for full,key in [(True,'full_us'),(False,'partial_us')]:arrays[name+'_'+key][qi]=simulate([req],banks=256,channels=16,tr=2.72,cbw=24000.,slots=2,full=full,outstanding=32)['service_us']
  for metric in entry['means']:
   v=arrays[name+'_'+metric];entry['means'][metric]=float(v.mean());entry['p95'][metric]=float(np.quantile(v,.95))
 # All reference rows must be corrected before paired differences are computed.
 for name,entry in report['results'].items():
  for metric in entry['means']:
   v=arrays[name+'_'+metric];delta=arrays['recursive_geometry_'+metric]-v;err=1.96*delta.std(ddof=1)/np.sqrt(len(v));entry['paired_reference_savings'][metric]={'mean':float(delta.mean()),'ci95':[float(delta.mean()-err),float(delta.mean()+err)]}
 report.update(trace=native,scope='Native GPU validation candidates, independent single-query HBF service model',correction={'cpu_source':trace,'candidate_sets_changed_queries':len(changed),'queries_reused_exactly':len(cpu)-len(changed),'rationale':'All queries independent and identical sorted page requests produce identical deterministic replay; changed rows recomputed exactly.'})
 (r/f'bank_native_validation_{op}.json').write_text(json.dumps(report,indent=2));np.savez(r/f'bank_native_validation_{op}.npz',**arrays)
 print(op,json.dumps({name:v['means'] for name,v in report['results'].items()}),flush=True)

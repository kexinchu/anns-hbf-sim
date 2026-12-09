import csv,json,glob,re
from pathlib import Path
import numpy as np
rows=list(csv.DictReader(open('diagnostics.csv')));summary={}
for B in [1,32,2048]:
 summary[str(B)]={}
 for v in ['native','plain','stage','traffic']:
  r=[x for x in rows if int(x['B'])==B and x['variant']==v]
  summary[str(B)][v]=dict(median_us=float(np.median([float(x['elapsed_us']) for x in r])),recall_range=[min(float(x['recall']) for x in r),max(float(x['recall']) for x in r)])
phases=['init','seed_control','internal_selection','parent_claim','hash_bookkeeping','neighbor_load','neighbor_filter','distance_load_compute','cta_sync','output','unused']
stage={}
log=Path('diag.log').read_text()
for B in [1,32,2048]:
 threads=int(re.search(r'probe stage B='+str(B)+r' threads=(\d+)',log)[1]);a=np.concatenate([np.fromfile(p,np.uint64).reshape(B*8,32,12)[:,:threads//32,:] for p in glob.glob(f'diag_b{B}_*_stage_*.ticks')],axis=0)
 sums=a[:,:,:11].sum(axis=(0,1)).astype(float);w0=a[:,0,:11].sum(axis=0).astype(float)
 stage[str(B)]=dict(threads=threads,warp_cycle_fraction={k:float(x/sums.sum()) for k,x in zip(phases,sums)},warp0_cycle_fraction={k:float(x/w0.sum()) for k,x in zip(phases,w0)},mean_iterations=float(a[:,0,11].mean()),scope='Instrumented source kernel warp-observed cycles; not native wall-time fractions. Native/source perturbation must be assessed separately.')
traffic={}
for p in sorted(glob.glob('*_traffic_*.counts')):
 B=int(re.search(r'_b(\d+)',p)[1]);counts=np.fromfile(p,np.uint32).reshape(B,8,4);raw=np.memmap(p[:-7]+'.visits',np.uint32,mode='r');pos=0;queries=[];ucta=0
 for q in range(B):
  start=pos
  for c in range(8):
   n=int(counts[q,c,0]);ucta+=len(np.unique(raw[pos:pos+n]));pos+=n
  queries.append(len(np.unique(raw[start:pos])))
 assert pos==len(raw)
 total=pos;uq=sum(queries);global_unique=len(np.unique(raw))
 traffic[p[:-7]]=dict(B=B,distance_evaluations=total,unique_query_vector_pairs=uq,unique_within_each_cta_sum=ucta,unique_batch_vectors=global_unique,repeat_fraction_within_query=1-uq/total,repeat_fraction_within_cta=1-ucta/total,cross_cta_duplicate_fraction=(ucta-uq)/total,logical_vector_bytes=total*800,current_path_unique_query_vector_bytes=uq*800,infinite_vector_cache_lower_bound_bytes=global_unique*800,neighbor_ids_loaded=int(counts[:,:,1].sum()),neighbors_rejected_before_distance=int(counts[:,:,2].sum()),max_cta_visits=int(counts[:,:,0].max()),scope='Logical requests, not physical DRAM traffic; duplicate distance requests are opportunities, not zero-cost savings.')
out=dict(timing=summary,stage=stage,traffic=traffic);Path('diagnostic_summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))

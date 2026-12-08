import json,numpy as np,hashlib
from pathlib import Path
p=Path(__file__).parent;data=json.loads((p/'results.json').read_text());rows=data['rows'];rows+=json.loads((p/'results_fast.json').read_text())['rows'];summary=[]
for B in sorted(set(r['batch'] for r in rows)):
 for method in sorted(set(r['method'] for r in rows if r['batch']==B)):
  rr=[r for r in rows if r['batch']==B and r['method']==method];gr=[r for r in rr if r['graph_gpu_span_ms']];lat=np.array([r['wall_ms'] for r in rr]);coverage={rep:sum(r['batch'] for r in rr if r['repeat']==rep) for rep in sorted(set(r['repeat'] for r in rr))}
  z=dict(batch=B,method=method,n_calls=len(rr),coverage_queries=coverage,wall_ms_mean=float(lat.mean()),wall_ms_range=[float(lat.min()),float(lat.max())],qps=B/lat.mean()*1000,recall=float(np.mean([r['recall'] for r in rr])),mismatch_queries=sum(r['mismatch_queries'] for r in rr),graph_gpu_span_ms_mean=float(np.mean([np.mean(r['graph_gpu_span_ms']) for r in gr])),stages_gpu_event_envelope_ms={k:float(np.mean([r['stages_gpu_event_envelope_ms'][k] for r in rr])) for k in rr[0]['stages_gpu_event_envelope_ms']},metadata_host_ms=float(np.mean([r['metadata'].get('host_metadata_wall_ns',0)/1e6 for r in rr])),metadata_device_ms=float(np.mean([r['metadata'].get('device_metadata_wall_ns',0)/1e6 for r in rr])),score_bytes_mean=float(np.mean([r['score_bytes'] for r in rr])),max_live_bytes=max(r['live_pool_bytes'] for r in rr),max_device_allocated_bytes=max(r['device_allocated_bytes'] for r in rr),useful_pairs_mean=float(np.mean([r['useful_pairs'] for r in rr])),weighted_real_reuse_mean=float(np.mean([r['weighted_real_reuse'] for r in rr])),uniondense_useful_pair_fraction=sum(r['useful_pairs'] for r in rr)/sum(r['union_dense_pairs'] for r in rr),pair_padding=sum(r['executed_tile_pairs'] for r in rr)/sum(r['useful_pairs'] for r in rr),K_executed=rr[0]['K_executed'],combined_flops_padding=sum(r['executed_flops'] for r in rr)/sum(r['useful_flops'] for r in rr),useful_wall_TFLOPs=sum(r['useful_flops'] for r in rr)/sum(r['wall_ms'] for r in rr)/1e9)
  z['geometry_metric_scope']='Static arithmetic geometry, not measured issued instructions or utilization'
  if method.startswith('scan'):
   z['tile_capacity_padding']=z['pair_padding'];z['pair_padding']=1.0;z['combined_flops_padding']=1.0;z['active_FMA_pairs_mean']=z['useful_pairs_mean'];z['tail_guard_note']='Raw executed_tile_pairs describes capacity; tail rows skip dot loops.'
  summary.append(z)
manifest={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in p.glob('routes*.npy')}
result=dict(summary=summary,routes_sha256=manifest,scope=data['scope'],graph_scope=data['graph_scope']);(p/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
# Materialize full geometry evidence without requiring readers to recompute it.
d=np.load('/home/kec23008/hbf-gpu-endtoend-2026-11-19/test2048.npz');sz=d['sizes'];geom=[]
for f in sorted(p.glob('routes_b*.npy')):
 routes=np.load(f);B=len(routes);c=np.bincount(routes.ravel(),minlength=4096);active=c>0;useful=int(np.sum(c*sz));unique=int(np.sum(sz[active]));entry=dict(route_file=f.name,sha256=manifest[f.name],batch=B,route_slots=int(routes.size),active_lists=int(active.sum()),useful_pairs=useful,unique_candidate_rows=unique,weighted_vector_reuse=useful/unique,uniondense_pairs=B*unique,uniondense_extra_pairs=B*unique-useful,uniondense_useful_fraction=useful/(B*unique),list_query_count_histogram={str(int(k)):int(v) for k,v in zip(*np.unique(c[active],return_counts=True))},active_list_sizes_quantiles={str(t):float(np.quantile(sz[active],t)) for t in [0,.1,.5,.9,.99,1]},tile_geometry={})
 for bm in [8,16,32]:
  qr=(c+bm-1)//bm*bm;nr=(sz+127)//128*128;cap=int(np.sum(qr*nr));entry['tile_geometry'][f'fused{bm}']=dict(BM=bm,BN=128,BK=16,K_logical=200,K_tile_extent=208,mn_capacity_pairs=cap,mn_over_useful=cap/useful,mnk_capacity_over_useful=cap*208/(useful*200),score_matrix_bytes=0)
 qr=np.where(active,1<<np.ceil(np.log2(np.maximum(c,1))).astype(np.int64),0);nr=(sz+511)//512*512;cap=int(np.sum(qr*nr));entry['tile_geometry']['bucketed']=dict(M_rounding='power of 2',N_multiple=512,K=200,mn_capacity_pairs=cap,mn_over_useful=cap/useful,score_matrix_bytes=cap*4)
 entry['tile_geometry']['grouped_exact']=dict(M='actual list rows',N='actual queries selecting list',K=200,mn_pairs=useful,matrix_padding_pairs=0,score_matrix_bytes=useful*4,shape_groups=len(set(zip(sz[active].tolist(),c[active].tolist()))))
 for tile in [128,1024]:entry['tile_geometry'][f'scan{tile}']=dict(candidate_tile_extent=tile,tile_capacity_pairs=int(np.sum(c*((sz+tile-1)//tile)*tile)),active_FMA_pairs=useful,K=200,note='Tail candidates are guarded before dot loop. Tile capacity is not executed FMA count; warp-lane activity needs profiler.')
 geom.append(entry)
(p/'geometry.json').write_text(json.dumps(geom,indent=2))

audit=[]
for r in rows:
 B,lo,method,rep=r['batch'],r['lo'],r['method'],r['repeat']
 a=np.load(p/f'answers_b{B}_{lo}_{method}_r{rep}.npy');b=np.load(p/f'answers_b{B}_{lo}_scan128_r0.npy')
 equal=np.all(np.sort(a,axis=1)==np.sort(b,axis=1),axis=1);audit.append(dict(batch=B,lo=lo,method=method,repeat=rep,checked_queries=len(a),mismatched_queries=int((~equal).sum())))
 assert equal.all(),audit[-1]
 h=hashlib.sha256(np.load(p/f'routes_b{B}_{lo}.npy').tobytes()).hexdigest();assert h==r['route_sha256']
(p/'cross_method_audit.json').write_text(json.dumps(dict(rows=audit,total_checked_query_outputs=sum(r['checked_queries'] for r in audit),mismatches=sum(r['mismatched_queries'] for r in audit),route_hash_agreement=True),indent=2))

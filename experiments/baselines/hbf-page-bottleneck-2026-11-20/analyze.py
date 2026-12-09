from pathlib import Path
import os,json,csv,hashlib,math
import numpy as np,faiss,cupy as cp
P=Path('/home/kec23008/hbf-page-bottleneck-2026-11-20');Q=Path('/home/kec23008/hbf-cuvs-batch-2026-11-20')
d=np.load('/home/kec23008/hbf-cutlass-2026-11-19/test2048.npz');q=np.load(Q/'queries4096.npz')['queries'];sizes=d['sizes'].astype(np.int64);offsets=d['offsets'].astype(np.int64)
assert os.environ['NVIDIA_TF32_OVERRIDE']=='0'
res=faiss.StandardGpuResources();res.setTempMemory(256*1024**2);res.setDefaultNullStreamAllDevices();cfg=faiss.GpuIndexFlatConfig();cfg.device=0
index=faiss.GpuIndexFlatIP(res,200,cfg);index.add(d['centroids'])
start=offsets[:-1]*800//4096;stop=((offsets[:-1]+sizes)*800+4095)//4096
def intervals(lists):
 out=[]
 for l in np.sort(np.unique(lists)):
  if sizes[l]==0:continue
  a,b=int(start[l]),int(stop[l])
  if out and a<=out[-1][1]:out[-1][1]=max(b,out[-1][1])
  else:out.append([a,b])
 return out
def count(ii):return sum(b-a for a,b in ii)
def banks(ii,n):
 h=np.zeros(n,np.int64)
 for a,b in ii:
  length=b-a;h+=length//n;h[(a+np.arange(length%n))%n]+=1
 return h
old=json.loads((Q/'summary.json').read_text());gpu={r['batch']:r for r in old['grouped']}
perbatch=[];summary=[];reference=None;route_audit=[]
for B in [64,128,256,512,1024,2048,4096]:
 rr=[];routes=[]
 for lo in range(0,4096,B):
  dq=cp.asarray(q[lo:lo+B]);dr=cp.empty((B,256),cp.int64);dd=cp.empty((B,256),cp.float32)
  index.search_c(B,faiss.cast_integer_to_float_ptr(dq.data.ptr),256,faiss.cast_integer_to_float_ptr(dd.data.ptr),faiss.cast_integer_to_idx_t_ptr(dr.data.ptr));routes.append(cp.asnumpy(dr))
 routes=np.concatenate(routes).astype(np.int32)
 if reference is None:reference=np.sort(routes,axis=1)
 sorted_routes=np.sort(routes,axis=1)
 route_audit.append(dict(batch=B,queries_with_route_set_difference_vs_B64=int(np.any(reference!=sorted_routes,axis=1).sum())))
 np.save(P/f'routes_B{B}.npy',routes)
 perq=np.array([count(intervals(r)) for r in routes],np.int64)
 cached_lists=set()
 for lo in range(0,4096,B):
  r=routes[lo:lo+B];lists=np.unique(r);ii=intervals(lists);pages=count(ii);bh=banks(ii,256);ch=banks(ii,16)
  old_cached_pages=count(intervals(np.array(sorted(cached_lists),np.int64)))
  cached_lists.update(map(int,lists));new_cached_pages=count(intervals(np.array(sorted(cached_lists),np.int64)))
  g=gpu[B];core=sum(g['stages_ms'][k] for k in ['gemm','local_top10','global_merge'])
  perquery=int(perq[lo:lo+B].sum());bytes_=pages*4096
  row=dict(batch=B,query_offset=lo,unique_lists=len(lists),unique_vectors=int(sizes[lists].sum()),unique_pages=pages,page_bytes=bytes_,page_rounding_bytes=bytes_-int(sizes[lists].sum())*800,independent_query_pages=perquery,independent_query_page_bytes=perquery*4096,warm_cache_new_pages=new_cached_pages-old_cached_pages,max_bank_pages=int(bh.max()),min_bank_pages=int(bh.min()),max_channel_pages=int(ch.max()),gpu_score_select_ms=core,gpu_endpoint_ms=g['wall_ms'],break_even_effective_GBs=bytes_/core/1e6,independent_break_even_GBs=perquery*4096/core/1e6,legacy_bank_floor_ms=float(bh.max())*2.72/1000,legacy_link_floor_ms=float(ch.max())*4096/24000/1000)
  row['legacy_resource_floor_ms']=max(row['legacy_bank_floor_ms'],row['legacy_link_floor_ms'])
  row['effective_bandwidth_service_ms']={str(bw):bytes_/(bw*1e6) for bw in [100,200,384,1000,3072]}
  row['sustainable_sense_us_threshold_256banks']=core*1000/float(bh.max())
  row['minimum_balanced_banks_at_2_72us']=math.ceil(pages*2.72/(core*1000))
  rr.append(row);perbatch.append(row)
 numeric=[k for k,v in rr[0].items() if isinstance(v,(int,float)) and k not in ['batch','query_offset']]
 s=dict(batch=B,batches=len(rr),**{k:float(np.mean([r[k] for r in rr])) for k in numeric})
 s['effective_bandwidth_service_ms']={str(bw):float(np.mean([r['effective_bandwidth_service_ms'][str(bw)] for r in rr])) for bw in [100,200,384,1000,3072]}
 s['unique_pages_min']=min(r['unique_pages'] for r in rr);s['unique_pages_max']=max(r['unique_pages'] for r in rr)
 s['cold_pass_pages']=sum(r['unique_pages'] for r in rr);s['warm_cache_pass_pages']=sum(r['warm_cache_new_pages'] for r in rr)
 s['batch_coalescing_factor']=s['independent_query_pages']/s['unique_pages'];summary.append(s)
 print(json.dumps(s),flush=True)
out=dict(assumptions=dict(page_bytes=4096,vector_bytes=800,raw_index_bytes=8000000000,layout='Original packed list-concatenated FP32 vectors, byte base zero; no page-alignment padding between lists',metadata='Centroids, list metadata, IDs resident; raw vectors initially cold',reads='Full IVF lists, one read per distinct page per batch, no persistent raw-vector cache in primary scenario',bank_mapping='page_id modulo256; channel page_id modulo16',legacy='256banks,16channels,tR2.72us,24GB/s/channel; resource floors only, not calibrated hardware latency',bandwidth_sweep='Achieved full-page response bandwidth scenarios; 1/3.072TB/s are separate hypotheticals, not attainable by the frozen256bank2.72us model'),route_set_audit=route_audit,summary=summary,batches=perbatch)
(P/'results.json').write_text(json.dumps(out,indent=2))
with (P/'summary.csv').open('w') as f:
 flat=[{k:v for k,v in r.items() if not isinstance(v,dict)} for r in summary];w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)

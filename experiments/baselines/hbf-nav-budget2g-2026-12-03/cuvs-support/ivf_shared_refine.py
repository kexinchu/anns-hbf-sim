kernel=cp.RawKernel(r'''extern "C" __global__ void score(const float*cache,const float*miss,const int*src,const float*q,float*out,int b,int c,int R,int start){int w=(blockIdx.x*256+threadIdx.x)/32,l=threadIdx.x%32;if(w>=b*c)return;int qi=w/c,j=w%c,s=src[w];if(s==(-2147483647-1)){if(l==0)out[qi*R+start+j]=3.402823466e+38F;return;}const float*x=s>=0?cache+(long long)s*512:miss+(long long)(-s-1)*512;float v=0;for(int d=l;d<512;d+=32){float z=x[d]-q[qi*512+d];v=fmaf(z,z,v);}for(int z=16;z;z/=2)v+=__shfl_down_sync(0xffffffff,v,z);if(l==0)out[qi*R+start+j]=v;}''','score')
def ordered_keys(dist,indices):
 bits=cp.where(dist==0,cp.uint32(0),dist.view(cp.uint32));ordered=bits^cp.where((bits>>31)!=0,cp.uint32(0xffffffff),cp.uint32(0x80000000));keys=(ordered.astype(cp.uint64)<<cp.uint64(32))|indices.astype(cp.uint64);return cp.where(indices==np.iinfo(np.uint32).max,cp.uint64(0xffffffffffffffff),keys)
copy_done=cp.cuda.Event(disable_timing=True)
push=lambda name:cp.cuda.nvtx.RangePush(name) if a.profile else None
pop=lambda:cp.cuda.nvtx.RangePop() if a.profile else None
profile_events=[]
topk_events=[]
def refine(hostids,validate=False,device_ids=None):
 copy_pending=False
 traffic=dict(requested_vector_count=int((hostids<N).sum()),padding_slots=int((hostids>=N).sum()),cold_request_count=0,requested_vector_bytes=int((hostids<N).sum()*2048),unique_miss_vector_bytes=0,staged_h2d_bytes=0,cold_page_deliveries=0,cache_hit_requests=0);cold_all=[]
 for lo in range(0,a.R,block):
  if copy_pending:copy_done.synchronize()  # pinned hv and prior sm may only be reused after H2D completes
  push('cache_lookup')
  count=min(block,a.R-lo);wanted=hostids[:,lo:lo+count].reshape(-1).astype(np.int64);wanted_pages=wanted//2
  valid_wanted=wanted<N;slots=np.searchsorted(cache_pages,wanted_pages);hit=(slots<cache_count)&valid_wanted
  if cache_count:hit &= cache_pages[np.minimum(slots,cache_count-1)]==wanted_pages
  sm=np.full(len(wanted),np.iinfo(np.int32).min,dtype=np.int32);sm[hit]=(slots[hit]*2+wanted[hit]%2).astype('i4')
  cold=valid_wanted&~hit;cold_ids=wanted[cold];cold_pages=np.unique(cold_ids//2);cold_all.append(cold_pages);traffic['cache_hit_requests']+=int(hit.sum());traffic['cold_request_count']+=int(cold.sum());traffic['unique_miss_vector_bytes']+=int(len(np.unique(cold_ids))*2048);traffic['cold_page_deliveries']+=len(cold_pages)
  pop();push('CPU_gather')
  if a.feed=='page':
   np.take(pages,cold_pages,axis=0,out=hv.reshape(-1,1024)[:len(cold_pages)]);transferred=len(cold_pages)*2;sm[cold]=-(np.searchsorted(cold_pages,cold_ids//2)*2+cold_ids%2+1)
  else:
   unique=np.unique(cold_ids);np.take(raw,unique,axis=0,out=hv[:len(unique)]);transferred=len(unique);sm[cold]=-(np.searchsorted(unique,cold_ids)+1)
  pop();push('H2D')
  if transferred:staging[:transferred].set(hv[:transferred])
  mapping[:len(sm)].set(sm);copy_done.record();copy_pending=True;traffic['staged_h2d_bytes']+=transferred*2048
  pop();push('refine_distance')
  if a.profile:
   e0=cp.cuda.Event();e1=cp.cuda.Event();e0.record()
  kernel(((len(wanted)+7)//8,),(256,),(cache,staging,mapping,q,scores,B,count,a.R,lo))
  if a.profile:e1.record();profile_events.append((e0,e1))
  pop()
 traffic['distinct_cold_4k_pages']=int(len(np.unique(np.concatenate(cold_all))))
 push('exact_topk')
 if a.profile:
  kt0=cp.cuda.Event();kt1=cp.cuda.Event();kt0.record()
 dids=cp.asarray(hostids) if device_ids is None else device_ids;keys=ordered_keys(scores,dids);order=cp.argsort(keys,axis=1)[:,:10];danswer=cp.take_along_axis(dids,order,axis=1)
 if a.profile:kt1.record();topk_events.append((kt0,kt1))
 pop();push('output_D2H');answer=danswer.get();pop()
 if validate:
  gs=scores.get();assert np.isfinite(gs).all()
  for qi in range(B):
   ok=hostids[qi]<N;z=np.asarray(raw[hostids[qi][ok]],dtype='f4')-hq[qi];ref=np.full(a.R,np.finfo(np.float32).max,dtype='f4');ref[ok]=np.sum(z*z,axis=1,dtype='f4');assert np.allclose(gs[qi],ref,rtol=3e-6,atol=1e-5),'distance gate'
   expected=hostids[qi][np.lexsort((hostids[qi],gs[qi]))[:10]];assert np.array_equal(expected,answer[qi]),'exact packed-key top-k gate'
 return answer,traffic

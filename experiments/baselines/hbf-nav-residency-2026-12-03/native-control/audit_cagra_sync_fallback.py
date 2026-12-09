"""Calibration-only stream audit. Not a benchmark; do not run beside other GPU tasks."""
import os,faulthandler
faulthandler.enable()
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='1'
import argparse,json,threading,time,hashlib,socket
assert socket.gethostname().split('.')[0]=='cloudsys02'
from pathlib import Path
import numpy as np
import cupy as cp
import rmm
from rmm.allocators.cupy import rmm_cupy_allocator
from cuvs.neighbors import cagra
from cuvs.common import Resources
from cagra_control import guard,monitor,mapped
P=Path('/home/kec23008/hbf-nav-residency-2026-12-03/native-control')
def main():
 a=argparse.ArgumentParser();a.add_argument('--out',required=True);a.add_argument('--mode',choices=['legacy_resource_sync'],default='legacy_resource_sync');z=a.parse_args();out=Path(z.out);out.mkdir(exist_ok=False,parents=True)
 guard(out);stop=threading.Event();threading.Thread(target=monitor,args=(out,stop),daemon=True).start()
 mr=rmm.mr.StatisticsResourceAdaptor(rmm.mr.LimitingResourceAdaptor(rmm.mr.CudaMemoryResource(),4<<30));rmm.mr.set_current_device_resource(mr);cp.cuda.set_allocator(rmm_cupy_allocator)
 cp.cuda.runtime.free(0);initial_free,total=cp.cuda.runtime.memGetInfo();physical_peak=total-initial_free
 idx=cagra.load(str(P/'pq128/index.bin'));cp.cuda.runtime.deviceSynchronize()
 gt=np.load('/home/kec23008/hbf-diskann-2026-11-23/exact_l2_ids.npy')[4096:4608,:10];qualityrows=[]
 sp=cagra.SearchParams(itopk_size=1024,search_width=1,algo='multi_cta')
 queries=np.array(mapped('/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin')[4096:4608],copy=True)
 raw=mapped('/home/kec23008/ANNS-Data/LAION10M/base.10M.fbin')
 score=cp.RawKernel(r'''extern "C" __global__ void score(const float*x,const float*q,float*out,int n,int R){int w=(blockIdx.x*256+threadIdx.x)/32,l=threadIdx.x%32;if(w>=n)return;float s=0;for(int d=l;d<512;d+=32){float v=x[(long long)w*512+d]-q[(long long)(w/R)*512+d];s=fmaf(v,v,s);}for(int z=16;z;z/=2)s+=__shfl_down_sync(0xffffffff,s,z);if(l==0)out[w]=s;}''','score')
 metadata=[];outputs={};distoutputs={};score_equal=True
 for mode in [z.mode]:
  print('MODE',mode,flush=True)
  stream=cp.cuda.Stream(non_blocking=True) if mode.startswith('explicit_nonzero') else cp.cuda.Stream.null
  with stream:
   print('RESOURCE',int(stream.ptr),flush=True);res=Resources(stream=stream.ptr);print('RESOURCE_READY',flush=True)
   for rep in range(3):
    idsall=[];dsall=[];scoreall=[];answerall=[]
    for lo in range(0,512,128):
     print('BATCH',mode,rep,lo,flush=True);q=cp.asarray(queries[lo:lo+128]);qready=cp.asnumpy(q);assert np.array_equal(qready,queries[lo:lo+128])
     # The query check synchronizes input only. Output barriers are the tested distinction.
     e0=cp.cuda.Event();e1=cp.cuda.Event();e0.record();dd,ii=cagra.search(sp,idx,q,1024,resources=res);e1.record()
     print('SEARCH_RETURNED',flush=True);cai=dict(ii.__cuda_array_interface__);dd=cp.asarray(dd);ii=cp.asarray(ii)
     if mode in ['legacy_resource_sync','explicit_nonzero_sync']:res.sync()
     elif mode=='legacy_event':e1.synchronize()
     # explicit_nonzero: same-stream consumers are ordered without host search barrier.
     ids=ii.get();ds=dd.get();res.sync();cp.cuda.runtime.deviceSynchronize()
     assert np.isfinite(ds).all() and np.all(ids<10004480)
     order=np.lexsort((ids,ds),axis=1);ids=np.take_along_axis(ids,order,axis=1);ds=np.take_along_axis(ds,order,axis=1);idsall.append(ids);dsall.append(ds)
     pair=[]
     for rr in [1024,512]:
      x=cp.asarray(np.ascontiguousarray(raw[ids[:,:rr].ravel()]));sc=cp.empty((128,rr),'f4');score(((sc.size+7)//8,),(256,),(x,q,sc,sc.size,rr));pair.append(sc.get())
      if rr==512:answerall.append(np.take_along_axis(ids[:,:512],cp.argsort(sc,axis=1)[:,:10].get(),axis=1))
      used=total-cp.cuda.runtime.memGetInfo()[0];physical_peak=max(physical_peak,used);assert physical_peak-(total-initial_free)<=4<<30
      del x,sc
     assert np.array_equal(pair[0][:,:512],pair[1]),'Same-candidate refinement differs by supplied R'
     scoreall.append(pair[1])
     metadata.append(dict(mode=mode,rep=rep,lo=lo,cupy_stream=int(stream.ptr),output_cai_stream=cai.get('stream'),output_cai_version=cai.get('version'),rmm_peak=int(mr.allocation_counts.peak_bytes)))
    ids=np.concatenate(idsall);ds=np.concatenate(dsall);np.savez(out/f'{mode}-rep{rep}.npz',ids=ids,approx_distances=ds,refine512_scores=np.concatenate(scoreall));outputs[(mode,rep)]=ids;distoutputs[(mode,rep)]=ds
    ans=np.concatenate(answerall);np.save(out/f'rep{rep}.ids.npy',ans);rr=np.array([len(set(a)&set(b))/10 for a,b in zip(ans,gt)]);qualityrows.append(dict(rep=rep,recall=float(rr.mean()),lower95=float(rr.mean()-1.645*rr.std(ddof=1)/np.sqrt(512))))
 (out/'metadata.json').write_text(json.dumps(metadata,indent=2))
 (out/'quality.json').write_text(json.dumps(qualityrows,indent=2))
 (out/'gate.json').write_text(json.dumps(dict(complete=True,passed=all(q['recall']>=.965 for q in qualityrows),queries=[4096,4608],same_candidate_refinement_equal=True,qualities=qualityrows,rmm_peak=int(mr.allocation_counts.peak_bytes),sampled_physical_algorithm_peak=physical_peak-(total-initial_free),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),index_bytes=(P/'pq128/index.bin').stat().st_size,index_mtime_ns=(P/'pq128/index.bin').stat().st_mtime_ns),indent=2));print(json.dumps(qualityrows),flush=True);stop.set();return
 summary=[]
 for (mode,rep),ids in outputs.items():
  ref=outputs[(mode,0)];gold=outputs[('explicit_nonzero',0)]
  summary.append(dict(mode=mode,rep=rep,within_mode_changed_queries=int(np.any(ids!=ref,axis=1).sum()),vs_explicit_changed_queries=int(np.any(ids!=gold,axis=1).sum()),prefix512_changed_queries=int(np.any(ids[:,:512]!=gold[:,:512],axis=1).sum())))
 legal=['explicit_nonzero','explicit_nonzero_sync'];ref=outputs[('explicit_nonzero',0)];rd=distoutputs[('explicit_nonzero',0)]
 stable=all(np.array_equal(outputs[(m,r)],ref) and np.array_equal(distoutputs[(m,r)],rd) for m in legal for r in range(3))
 (out/'gate.json').write_text(json.dumps(dict(complete=True,legal_stream_candidates_and_distances_stable=stable,same_candidates_refine512_1024_equal=True,queries=[4096,4608],source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),index_bytes=(P/'pq128/index.bin').stat().st_size,index_mtime_ns=(P/'pq128/index.bin').stat().st_mtime_ns,reference_sha256=hashlib.sha256((out/'explicit_nonzero-rep0.npz').read_bytes()).hexdigest()),indent=2))
 (out/'metadata.json').write_text(json.dumps(metadata,indent=2));(out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary));stop.set()
if __name__=='__main__':main()

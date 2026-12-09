"""Raw128 scoring microbenchmark; eligibility is gated in runtime, never inferred here."""
import ctypes as C,json
import numpy as np
from native_benchmark import Inputs,lib,address,ptr,R,D,stats
lib.exact_all.argtypes=[ptr,ptr,ptr,C.c_int,ptr,ptr,ptr,ptr,ptr,ptr,C.c_int,ptr,ptr,ptr,ptr,C.c_int,C.c_int]
def bench(data,mask,cap=32,flush=0):
 base=np.load(D/'base.npy',mmap_mode='r');out=np.full((data.nw,4),-1,np.int32);stage=np.zeros(data.nw);query=np.zeros(data.nq);counts=np.zeros(data.nw,np.int32)
 lib.set_flush_mb(flush)
 lib.exact_all(address(base),address(mask),address(data.q),data.nq,address(data.qoff),address(data.foff),address(data.fids),address(data.koff),address(data.kids),address(data.kscores),4,address(out),address(stage),address(query),address(counts),1,cap)
 return stage,query,counts
if __name__=='__main__':
 data=Inputs('validation');upper=np.ascontiguousarray(np.load(D/'upper_node_mask.npy'),np.uint8);allmask=np.ones(len(upper),np.uint8)
 result={'scope':'native local CPU exact128 scoring+top4 merge with knownqueue; actual frontier IDs from validation; allmask caps are timing-only and never runtime permission to read unresident full vectors','query_count':data.nq,'clock_pair_median_us':lib.timer_overhead(100000),'caps':{}}
 observations=[]
 for cap in [0,1,4,8,16,32]:
  runs=[bench(data,allmask,cap) for _ in range(3)];stage=np.median(np.stack([x[0] for x in runs]),axis=0);query=np.median(np.stack([x[1] for x in runs]),axis=0);cold,coldq,counts=bench(data,allmask,cap,64)
  result['caps'][str(cap)]={'warm_stage_us':stats(stage),'cold_stage_us':stats(cold),'mean_scored_vectors':float(counts.mean()),'query_us':stats(query),'cold_query_us':stats(coldq)}
  np.savez_compressed(R/f'native_exact_validation_cap{cap}.npz',stage_us=stage,cold_stage_us=cold,counts=counts,query_offsets=data.qoff)
  observations.extend(zip(counts.tolist(),stage.tolist(),cold.tolist()))
  print(cap,result['caps'][str(cap)],flush=True)
 us,uq,uc=bench(data,upper,32);cs,cq,_=bench(data,upper,32,64)
 result['upper_only']={'warm_stage_us':stats(us),'cold_stage_us':stats(cs),'mean_scored_vectors':float(uc.mean())}
 np.savez_compressed(R/'native_exact_validation_upper.npz',stage_us=us,cold_stage_us=cs,counts=uc,query_offsets=data.qoff)
 # Bin by actual candidate count; simple fit is an approximation for replay,
 # not a GPU model. Preserve bins so caller need not assume linearity.
 result['by_count']={}
 o=np.array(observations)
 for n in np.unique(o[:,0]).astype(int):
  rows=o[o[:,0]==n];result['by_count'][str(n)]={'warm_median_us':float(np.median(rows[:,1])),'cold_median_us':float(np.median(rows[:,2])),'samples':len(rows)}
 ns=np.array([int(n) for n in result['by_count']]);ys=np.array([result['by_count'][str(n)]['warm_median_us'] for n in ns]);yc=np.array([result['by_count'][str(n)]['cold_median_us'] for n in ns]);x=np.c_[np.ones(len(ns)),ns]
 result['warm_linear_intercept_pervector_us']=np.linalg.lstsq(x,ys,rcond=None)[0].tolist();result['cold_linear_intercept_pervector_us']=np.linalg.lstsq(x,yc,rcond=None)[0].tolist()
 (R/'native_exact_validation.json').write_text(json.dumps(result,indent=2))

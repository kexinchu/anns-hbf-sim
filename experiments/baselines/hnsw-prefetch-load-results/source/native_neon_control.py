"""Optimized CPU cost control; approximate scores permit reassociation."""
import ctypes as C,json,numpy as np
import native_benchmark as nb
old=nb.lib;fast=C.CDLL(str(nb.R/'libnative_score_neon.dylib'))
for n in ['score_all','graph_all','timer_overhead','set_flush_mb']:
 getattr(fast,n).argtypes=getattr(old,n).argtypes;getattr(fast,n).restype=getattr(old,n).restype
fast.set_native_qos.restype=C.c_int;fast.set_native_qos();nb.lib=fast
import native_exact_benchmark as ne
ne.lib=fast;fast.exact_all.argtypes=[nb.ptr,nb.ptr,nb.ptr,C.c_int,nb.ptr,nb.ptr,nb.ptr,nb.ptr,nb.ptr,nb.ptr,C.c_int,nb.ptr,nb.ptr,nb.ptr,nb.ptr,C.c_int,C.c_int]
data=nb.Inputs('validation');out={'scope':'sameactual nativeCPU kernels compiled -O3 -ffast-math with explicitARM NEON L2 reduction; validationonly; userinitiatedQoS; graphcost unchanged','models':{}}
for model in ['pq4','pq8','pq16','pca4','pca8','pca16','pq4c','pq8c','pq16c','pq4t','pq8t','pq16t']:
 runs=[data.scores(model) for _ in range(3)];un=[data.scores(model,instrument=False) for _ in range(5)]
 prep=np.median(np.stack([x['prep_us'] for x in runs]),axis=0);stage=np.median(np.stack([x['stage_us'] for x in runs]),axis=0);q=np.median(np.stack([x['query_us'] for x in un]),axis=0)
 cold=data.scores(model,flush_mb=64);cu=data.scores(model,flush_mb=64,instrument=False)
 validation=nb.validate_numpy(data,model,runs[0]['parent_ids'])
 out['models'][model]={'prep_us':nb.stats(prep),'stage_us':nb.stats(stage),'uninstrumented_query_us':nb.stats(q),'cold_prep_us':nb.stats(cold['prep_us']),'cold_stage_us':nb.stats(cold['stage_us']),'cold_uninstrumented_query_us':nb.stats(cu['query_us']),'numpy_validation':validation}
 np.savez_compressed(nb.R/f'native_neon_validation_{model}.npz',parent_ids=runs[0]['parent_ids'],prep_us=prep,stage_us=stage,query_us=q,cold_prep_us=cold['prep_us'],cold_stage_us=cold['stage_us'],cold_query_us=cu['query_us'],query_offsets=data.qoff)
 (nb.R/'native_neon_validation.json').write_text(json.dumps(out,indent=2));print(model,prep.mean(),stage.mean(),q.mean(),validation,flush=True)
# Exactcachedbaseline receives the SAME compilation optimization.
observations=[];out['exact_caps']={};mask=np.ones(1_000_000,np.uint8)
for cap in [0,1,4,8,16,32]:
 runs=[ne.bench(data,mask,cap) for _ in range(3)];stage=np.median(np.stack([x[0] for x in runs]),axis=0);cold,cq,counts=ne.bench(data,mask,cap,64)
 observations.extend(zip(counts.tolist(),stage.tolist(),cold.tolist()));out['exact_caps'][str(cap)]={'stage_us':nb.stats(stage),'cold_stage_us':nb.stats(cold),'mean_vectors':float(counts.mean())}
o=np.asarray(observations);out['exact_by_count']={}
for n in np.unique(o[:,0]).astype(int):
 z=o[o[:,0]==n];out['exact_by_count'][str(n)]={'warm_median_us':float(np.median(z[:,1])),'cold_median_us':float(np.median(z[:,2])),'warm_mean_us':float(z[:,1].mean()),'cold_mean_us':float(z[:,2].mean())}
ns=np.array([int(n) for n in out['exact_by_count']]);x=np.c_[np.ones(len(ns)),ns]
for field in ['warm_median','cold_median','warm_mean','cold_mean']:
 y=np.array([out['exact_by_count'][str(n)][field+'_us'] for n in ns]);out['exact_'+field+'_intercept_slope']=np.linalg.lstsq(x,y,rcond=None)[0].tolist()
(nb.R/'native_neon_validation.json').write_text(json.dumps(out,indent=2))

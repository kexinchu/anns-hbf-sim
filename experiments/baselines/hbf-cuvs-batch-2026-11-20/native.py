from pathlib import Path
import os,time,json,ctypes as C
import numpy as np,cupy as cp
P=Path('/home/kec23008/hbf-cuvs-batch-2026-11-20')
# Reuse the audited native index importer without its timing loop.
s=Path('/home/kec23008/hbf-native-cuvs-2026-11-20/run_native.py').read_text().split('rows=[]')[0]
s=s.replace("P=Path('/home/kec23008/hbf-native-cuvs-2026-11-20')","P=Path('/home/kec23008/hbf-cuvs-batch-2026-11-20')")
s=s.replace("P/'libnative.so'","Path('/home/kec23008/hbf-native-cuvs-2026-11-20/libnative.so')")
exec(s)
d=np.load(P/'queries4096.npz');queries=d['queries'];gt=d['gt'];reference=np.load(P/'reference_answers.npy')
profile=bool(os.environ.get('PROFILE_BATCH'));rows=[]
def run(q,trace_label=None):
 st.synchronize()
 if trace_label:cp.cuda.nvtx.RangePush(trace_label)
 t=time.perf_counter_ns();events=[cp.cuda.Event() for _ in range(4)];events[0].record()
 dq=cp.asarray(q);di=cp.empty((len(q),10),cp.int64);ds=cp.empty((len(q),10),cp.float32);events[1].record()
 assert lib.search(ctx,dq.data.ptr,len(q),256,di.data.ptr,ds.data.ptr)==0;events[2].record()
 ans=cp.asnumpy(di);events[3].record();st.synchronize();wall=(time.perf_counter_ns()-t)/1e6
 if trace_label:cp.cuda.nvtx.RangePop()
 return ans,dict(wall_ms=wall,stages_ms={k:cp.cuda.get_elapsed_time(events[i],events[i+1]) for i,k in enumerate(['input_transfer','native_search','result_transfer'])},rmm_live_bytes=lib.memory_current(),rmm_peak_bytes=lib.memory_peak(),cupy_reserved_bytes=cp.get_default_memory_pool().total_bytes(),device_free_bytes=cp.cuda.runtime.memGetInfo()[0])
for B in [64,128,256,512,1024,2048,4096]:
 for _ in range(2):run(queries[:B])
if profile:
 rt=C.CDLL('/home/kec23008/miniconda3/envs/gpu-anns/lib/libcudart.so.12');assert rt.cudaProfilerStart()==0
for B in [64,128,256,512,1024,2048,4096]:
 for rep in range(1 if profile else 6):
  aa=[]
  for lo in range(0,4096,B):
   ans,r=run(queries[lo:lo+B],f'native_B{B}_offset{lo}' if profile else None)
   r.update(batch=B,rep=rep,query_offset=lo,recall=float(np.mean([len(set(a)&set(b))/10 for a,b in zip(ans,gt[lo:lo+B])])),set_agreement=float(np.mean([set(a)==set(b) for a,b in zip(ans,reference[lo:lo+B])])))
   assert r['set_agreement']==1.,(B,lo,r['set_agreement'])
   assert r['rmm_peak_bytes']+r['cupy_reserved_bytes']<32*1024**3
   rows.append(r);aa.append(ans)
  np.save(P/f'native_B{B}_answers.npy',np.concatenate(aa))
  P.joinpath('native_profile_timing.json' if profile else 'native_results.json').write_text(json.dumps(rows,indent=2))
  rr=[r for r in rows if r['batch']==B and r['rep']==rep];print(B,rep,np.mean([r['wall_ms'] for r in rr]),flush=True)
if profile:assert rt.cudaProfilerStop()==0
print('COMPLETE',flush=True)

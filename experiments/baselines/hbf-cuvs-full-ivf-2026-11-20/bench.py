import sys
sys.path.insert(0,'/home/kec23008/hbf-official-topk-2026-11-20')
from accepted import *
TARGET=Path('/home/kec23008/hbf-cuvs-full-ivf-2026-11-20')
cp.get_default_memory_pool().set_limit(size=17*1024**3)
bridge=C.CDLL(str(TARGET/'libbridge.so'))
bridge.import_index.argtypes=[C.c_void_p]*6;bridge.import_index.restype=C.c_void_p
bridge.search_index.argtypes=[C.c_void_p]*4+[C.c_int,C.c_int]
bridge.audit_index.argtypes=[C.c_void_p]*6
for f in ['live_bytes','peak_bytes','reserved_bytes']:getattr(bridge,f).restype=C.c_ulonglong
hs=np.ascontiguousarray(sizes,dtype=np.int64);ho=np.ascontiguousarray(offsets,dtype=np.int64);centers=cp.asarray(d['centroids']);t=time.perf_counter()
handle=bridge.import_index(ptr(X),ptr(ID),hs.ctypes.data,ho.ctypes.data,ptr(centers),cp.cuda.get_current_stream().ptr)
assert handle,'index import failed'
import_seconds=time.perf_counter()-t
errors=cp.zeros(1,cp.uint64);check(bridge.audit_index(handle,ptr(X),ptr(ID),ptr(S),ptr(O),ptr(errors)));nerrors=int(errors.get()[0]);assert nerrors==0,nerrors
meta=dict(import_seconds=import_seconds,index_bitwise_mismatches=nerrors,index_rmm_live=bridge.live_bytes(),rmm_reserved=bridge.reserved_bytes(),pool_reserved=cp.get_default_memory_pool().total_bytes(),scope='Exact original centroid/list/vector/ID import, cuVS interleaved layout, InnerProduct FP32, B2048,nprobe256,k10; two indices co-resident for paired timing within32GiB; construction excluded')
TARGET.joinpath('index_audit.json').write_text(json.dumps(meta,indent=2));print('INDEX_AUDITED',meta,flush=True)
def full_search(probes=256):
 B=2048;marks=[];t=time.perf_counter_ns()
 def mark(n):e=cp.cuda.Event();e.record();marks.append((n,e))
 mark('start');Q=cp.asarray(q);neighbors=cp.empty((B,10),cp.int64);distances=cp.empty((B,10),cp.float32);mark('input_and_outputs')
 check(bridge.search_index(handle,ptr(Q),ptr(neighbors),ptr(distances),B,probes));mark('complete_cuvs_search');ans=cp.asnumpy(neighbors);mark('result_transfer');cp.cuda.runtime.deviceSynchronize();wall=(time.perf_counter_ns()-t)/1e6
 times={marks[i][0]:cp.cuda.get_elapsed_time(marks[i-1][1],marks[i][1]) for i in range(1,len(marks))}
 return ans,dict(wall_ms=wall,stages_ms=times,nprobe=probes,useful_flops=475681488800)
def validate(ans):
 rec=np.array([len(set(a)&set(b))/10 for a,b in zip(ans,gt)]);ag=np.array([set(a)==set(b) for a,b in zip(ans,ref)]);assert np.min(ans)>=0 and rec.mean()>=.95
 return dict(recall=float(rec.mean()),set_agreement=float(ag.mean()),good_fraction=float(np.mean(rec>=.9)))
if __name__=='__main__':
 for name,fn in [('composed',retrieve),('cuvs_full',full_search)]:
  for _ in range(3):ans,r=fn();print('warm',name,r['wall_ms'],validate(ans),flush=True)
 rows=[]
 for rep in range(12):
  jobs=[('composed',retrieve),('cuvs_full',full_search)]
  for name,fn in (jobs if rep%2==0 else jobs[::-1]):
   ans,r=fn();r.update(name=name,repeat=rep,**validate(ans),cupy_live=cp.get_default_memory_pool().used_bytes(),cupy_reserved=cp.get_default_memory_pool().total_bytes(),rmm_live=bridge.live_bytes(),rmm_peak=bridge.peak_bytes(),rmm_reserved=bridge.reserved_bytes());assert r['cupy_reserved']+r['rmm_reserved']<31*1024**3;rows.append(r);np.save(TARGET/('answers_'+name+'.npy'),ans)
  TARGET.joinpath('results.json').write_text(json.dumps(dict(rows=rows,index_audit=meta),indent=2));print('paired',rep,[(r['name'],r['wall_ms'],r['recall'],r['set_agreement']) for r in rows[-2:]],flush=True)
 print('COMPLETE',flush=True)

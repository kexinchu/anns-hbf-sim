"""Explicit isolated-stage graph diagnostic. Run ONLY in an assigned GPU1 window.
All kernels are unchanged. Real coarse routes/scores feed each stage. Isolated
stages have different cache states and their timings MUST NOT be added to infer
an end-to-end split. Event nodes inside graphs include device scheduling gaps.
"""
import os,sys
from pathlib import Path
requested=os.environ.get('STAGE_METHOD','grouped_fast_1024')
assert requested in ('grouped_fast_1024','bucketed_1024')
filename='run_fast.py' if 'fast' in requested else 'run.py'
s=Path(__file__).with_name(filename).read_text().split('\nmethods=')[0]
functions=r'''
 def matrix_only():
  if method=='grouped_fast':
   status=gblas.lib.cublasSgemmGroupedBatched(*ga)
   if status:raise RuntimeError(('stage_grouped',status))
  else:
   set_stream()
   for b in np.flatnonzero(hc):
    m,n,g=int(ms[b]),int(ns[b]),int(hc[b]);p=int(bo[b]);status=lib.cublasSgemmBatched(handle,1,0,n,m,200,C.byref(alpha),C.c_void_p(xp.data.ptr+p*8),200,C.c_void_p(qp.data.ptr+p*8),200,C.byref(beta),C.c_void_p(sp.data.ptr+p*8),n,g)
    if status:raise RuntimeError(status)
 def selector_only():
  if method=='grouped_fast':func['select_exact1024']((nt,),(256,),(scores,dso,counts,pairs,S,O,ID,tasks,pd,vals,out,B))
  else:
   for b in np.flatnonzero(hc):
    m,n,g=int(ms[b]),int(ns[b]),int(hc[b]);p=int(bo[b]);start=int(so[b]);func['select_scores1024']((g,m,(n+1023)//1024),(256,),(scores[start:],gl[p:],counts,pairs,S,O,ID,pd,vals,out,B,m,n))
'''
s=s.replace(' def merge():',functions+'\n def merge():')
diagnostic=r'''
 st=cp.cuda.Stream(non_blocking=True);stage_results={}
 def full_core():core();merge()
 if method=='grouped_fast':assert gblas.lib.cublasSetStream_v2(gblas.handle,C.c_void_p(st.ptr))==0
 try:
  for label,fn in [('matrix_only',matrix_only),('selector_only',selector_only),('global_merge_only',merge),('full_core_graph',full_core)]:
   with st:
    fn();st.synchronize();a,b=cp.cuda.Event(),cp.cuda.Event();st.begin_capture();assert record_external(C.c_void_p(a.ptr),C.c_void_p(st.ptr),1)==0;fn();assert record_external(C.c_void_p(b.ptr),C.c_void_p(st.ptr),1)==0;captured=st.end_capture()
   captured.launch(st);b.synchronize();tt=[]
   for _ in range(3):captured.launch(st);b.synchronize();tt.append(cp.cuda.get_elapsed_time(a,b))
   stage_results[label]=dict(graph_gpu_span_ms=tt,event_nodes=2,scope='External event nodes inside graph; device scheduling included. Isolated stage/cache state, non-additive. Not profiler kernel activity sum.')
  with st:full_core()
  st.synchronize();after=cp.asnumpy(fi)
  assert all(set(a)==set(b) for a,b in zip(after,ans)),('isolated stage altered results',method,B)
 finally:
  if method=='grouped_fast':assert gblas.lib.cublasSetStream_v2(gblas.handle,C.c_void_p(cp.cuda.Stream.null.ptr))==0
 result['isolated_stage_graphs']=stage_results
 result['stage_result_agreement']=True
'''
s=s.replace(' return ans,hr,result',diagnostic+'\n return ans,hr,result')
if os.environ.get('STAGE_VALIDATE_ONLY')=='1':
 import ast,hashlib
 ast.parse(s);print('AST_VALID',filename,hashlib.sha256(s.encode()).hexdigest());sys.exit(0)
exec(compile(s,str(Path(__file__).with_name(filename)),'exec'))
stage_rows=[]
for B in (128,1024):
 # compile/warm independently; the following endpoint and diagnostics are stored
 run(q[:B],requested)
 ans,routes,r=run(q[:B],requested)
 ref=np.load(ROOT/f'answers_b{B}_0_scan128_r0.npy')
 assert all(set(a)==set(b) for a,b in zip(ans,ref)),('crossmethod IDs',B)
 assert np.array_equal(routes,np.load(ROOT/f'routes_b{B}_0.npy'))
 r.update(batch=B,method=requested,lo=0,crossmethod_set_agreement=1.0)
 stage_rows.append(r)
 print('STAGES',B,requested,r['isolated_stage_graphs'],flush=True)
(ROOT/f'stages_{requested}.json').write_text(json.dumps(dict(rows=stage_rows,scope='Real heldout first batch only. GPU1 exclusive. Isolated graph diagnostics have different cache states and are non-additive; neither DRAM counter evidence nor kernel activity sums.',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))
print('STAGES_COMPLETE',requested,flush=True)

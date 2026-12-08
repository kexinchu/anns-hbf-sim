"""Independent all-heldout resident graph replay; fixed full-run source untouched."""
from pathlib import Path
import hashlib,json,sys
root=Path(__file__).resolve().parent;base=root/'bigann_int8.py';source=base.read_text()
old='    saved=[]\n'
new='''    @scoped
    def capture_service():
     resident();st.synchronize();start=cp.cuda.Event();end=cp.cuda.Event();st.begin_capture()
     check(record(V(start.ptr),V(st.ptr),1),'service event start');resident();check(record(V(end.ptr),V(st.ptr),1),'service event end')
     graph=st.end_capture();graph.launch(st);end.synchronize()
     return graph,start,end
    service_graph,service_start,service_end=capture_service()
    saved=[]
'''
assert source.count(old)==1;source=source.replace(old,new)
old="      ans,ms=run(lo);assert np.array_equal(ans,REF[lo:lo+B]),(B,N,rep,lo,'old REF');times.append(ms)"
new="""      stage(lo);st.synchronize()
      service_graph.launch(st);service_end.synchronize()
      ms=cp.cuda.get_elapsed_time(service_start,service_end)
      ans=cp.asnumpy(arrays['out'],stream=st)
      assert np.array_equal(ans,REF[lo:lo+B]),(B,N,rep,lo,'old REF');times.append(ms)"""
assert source.count(old)==1;source=source.replace(old,new)
source=source.replace("scope='host_u8_payload_to_returned_exact_top10_keys'","scope='resident_trace_gpu_graph_span'")
source=source.replace('batch_wall_ms=times','batch_gpu_span_ms=times')
source=source.replace("scope='Frozen real candidates; no candidate generation/storage/arrival batching delay. Ordinary host wall has no timing-event instrumentation.'","scope='Independent resident graph over every real heldout candidate batch. H2D and D2H occur outside timed event nodes. Conversion/norms+GEMM+eligible keys+top10 included; graph scheduling included, not kernel-active sum.'")
needle="  result['complete']=True;save();print('COMPLETE',flush=True)"
# Original line includes successful_shapes/status, so add independent source ledger near result creation.
old="  tensor_core_execution='Unverified: API success alone is not Tensor Core evidence',"
new="  independent_tracegraph_wrapper_sha256='"+hashlib.sha256(Path(__file__).read_bytes()).hexdigest()+"',\n"+old
assert source.count(old)==1;source=source.replace(old,new)
if '--validate-only' in sys.argv:
 import ast
 ast.parse(source);print('AST PASS',hashlib.sha256(source.encode()).hexdigest())
else:
 exec(compile(source,str(base),'exec'),{'__name__':'__main__','__file__':str(base)})

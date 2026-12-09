"""All-heldout graph replay with matched 32 MiB touch and all-repeat answers."""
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
      scoped(lambda:cp.add(arrays['eviction'],np.uint32(1),out=arrays['eviction']))()
      service_graph.launch(st);service_end.synchronize()
      ms=cp.cuda.get_elapsed_time(service_start,service_end)
      ans=cp.asnumpy(arrays['out'],stream=st)
      assert np.array_equal(ans,REF[lo:lo+B]),(B,N,rep,lo,'old REF');times.append(ms)"""
assert source.count(old)==1;source=source.replace(old,new)
source=source.replace("scope='host_u8_payload_to_returned_exact_top10_keys'","scope='resident_trace_gpu_graph_span'")
source=source.replace('batch_wall_ms=times','batch_gpu_span_ms=times')
source=source.replace("    for rep in range(a.reps):\n     times=[]", "    for rep in range(a.reps):\n     times=[];saved=[]")
source=source.replace('      if rep==0:saved.append(ans)','      saved.append(ans)')
old="     save();print('CONFIRMED',B,N,rep,flush=True)"
new="""     filename=f'answers_b{B}_n{N}_rep{rep}.npy';np.save(out/filename,np.concatenate(saved))
     answers.append(dict(file=filename,sha256=digest(out/filename),batch=B,columns=N,repeat=rep,query_start=128,query_count=896,query_order='ascending',batch_offsets=list(range(128,len(X),B))))
     rows[-1]['batch_offsets']=list(range(128,len(X),B))
     rows[-1]['cache_control']='32MiB cp.add on the same stream immediately before each graph launch, outside timed nodes; no hardware-certified cache eviction'
     save();print('CONFIRMED',B,N,rep,flush=True)"""
assert source.count(old)==1;source=source.replace(old,new)
old="    filename=f'answers_b{B}_n{N}.npy';np.save(out/filename,np.concatenate(saved));answers.append(dict(file=filename,sha256=digest(out/filename)))"
assert source.count(old)==1;source=source.replace(old,'')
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

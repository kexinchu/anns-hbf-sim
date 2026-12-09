from pathlib import Path
exec(Path('bench_final.py').read_text().split('bestbn=json.load')[0])
OUT=Path('/home/kec23008/hbf-retrieval-profile-2026-11-20');OUT.mkdir(exist_ok=True)
cl=C.CDLL('./libcutlass_occupancy.so');cl.launch.argtypes=[C.c_int,C.c_int,C.c_int,C.POINTER(A),C.c_void_p];cl.select_launch.argtypes=[C.c_int,C.c_int,C.POINTER(A),C.c_void_p];cl.pack_launch.argtypes=[C.c_void_p]*6+[C.c_int,C.c_void_p]
# Instrument actual submission boundaries; CUDA events and Nsight GPU records determine device time.
s=Path('bench.py').read_text();s=s[s.index('def run_cut('):s.index('def quality(')]
s=s.replace(';marks=[];wall=', ';sb=1024 if not fuse else bn;marks=[];wall=').replace('tiles=(S+bn-1)//bn','tiles=(S+sb-1)//sb').replace('cl.select_launch(bn,snt','cl.select_launch(sb,snt')
s=s.replace('e=cp.cuda.Event();e.record();marks.append((name,e))', '''e=cp.cuda.Event();e.record();marks.append((name,e))
  if name=='start':cp.cuda.nvtx.RangePush('retrieval_endpoint_B2048')
  else:cp.cuda.nvtx.RangePop()
  next_stage={'start':'01_input_transfer','input_transfer':'02_coarse_route','coarse_route':'03_gpu_group_pack_prepare','group_pack_prepare':'04_GEMM','gemm':'05_local_top10','local_top10':'06_global_merge','global_merge':'07_result_transfer'}
  if name in next_stage:cp.cuda.nvtx.RangePush(next_stage[name])''')
s=s.replace("times={marks[i][0]", "cp.cuda.nvtx.RangePop()\n times={marks[i][0]")
exec(s)
ref=np.load('final_answers_cut_exact.npy')
# Compile/allocate before capture. All measured calls still recompute routing and grouping.
for _ in range(3):ans,r=run_cut(1,False);quality(ans,ref)
rows=[]
for i in range(5):
 ans,r=run_cut(1,False);r.update(kind='instrumented_untraced',batch_id=i,**quality(ans,ref));rows.append(r)
cp.cuda.runtime.deviceSynchronize();cp.cuda.profiler.start()
for i in range(8):
 cp.cuda.nvtx.RangePush('resident_batch_'+str(i));ans,r=run_cut(1,False);cp.cuda.nvtx.RangePop();r.update(kind='captured_resident',batch_id=i,**quality(ans,ref));rows.append(r)
cp.cuda.nvtx.RangePush('full_index_refresh_stress');ans,r=run_cut(1,False,False,True);cp.cuda.nvtx.RangePop();r.update(kind='captured_full_index_refresh',batch_id=8,**quality(ans,ref));rows.append(r)
cp.cuda.runtime.deviceSynchronize();cp.cuda.profiler.stop()
OUT.joinpath('measurements.json').write_text(json.dumps(dict(rows=rows,scope='Same IVF4096 full-list FP32 retrieval, B2048; index build and query arrivals excluded; NVTX host ranges are submission scopes, GPU times from CUDA trace/events.',source_kernel='cutlass_occupancy.cu cfg1 materialized+1024 top10'),indent=2))
print('COMPLETE',flush=True)

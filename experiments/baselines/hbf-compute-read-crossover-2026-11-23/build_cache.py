from pathlib import Path
import subprocess
R=Path('/home/kec23008/hbf-existing-baselines-2026-11-19');P=Path('/home/kec23008/hbf-compute-read-crossover-2026-11-23');E=Path('/home/kec23008/miniconda3/envs/gpu-anns');S=R/'author-cuvs/cpp';G=S/'src/neighbors/ivf_rabitq/gpu_index'
s=(G/'searcher_gpu_quantize_query.cu').read_text();old='  RAFT_CUDA_TRY(cudaGetDeviceProperties(&dev_props, dev_id));';assert s.count(old)==1
s=s.replace(old,'  static thread_local int cached_id=-1;\n  static thread_local cudaDeviceProp cached_props{};\n  if(cached_id==dev_id){dev_props=cached_props;}\n  else{RAFT_CUDA_TRY(cudaGetDeviceProperties(&dev_props,dev_id));cached_id=dev_id;cached_props=dev_props;}')
(P/'query_cached.cu').write_text(s)
cmd=[str(E/'bin/nvcc'),'-std=c++17','-O3','-arch=sm_86','--extended-lambda','--expt-relaxed-constexpr','-Xcompiler=-fPIC,-fopenmp','-DHIGH_ACC_FAST_SCAN','-DLIBCUDACXX_ENABLE_EXPERIMENTAL_MEMORY_RESOURCE','-I'+str(G),'-I'+str(S/'include'),'-I'+str(E/'include/rapids'),'-I'+str(E/'include'),'-include',str(R/'raft_compat.hpp'),'-c',str(P/'query_cached.cu'),'-o',str(P/'query_cached.o')];subprocess.run(cmd,check=True)
(P/'cached').mkdir(exist_ok=True)
objs=[p for p in (R/'build').glob('*.o') if p.name!='searcher_gpu_quantize_query.o']+[P/'query_cached.o']
cmd=[str(E/'bin/nvcc'),'-shared','-Xcompiler=-fopenmp','-o',str(P/'cached/libauthor_rabitq.so')]+list(map(str,objs))+['-L'+str(E/'lib'),'-lcuvs','-lraft','-lrmm','-lrapids_logger','-lcublas','-lcublasLt','-lcusolver','-lcusparse','-Xlinker','-rpath','-Xlinker',str(E/'lib')];subprocess.run(cmd,check=True)
print('CACHE_BUILD_COMPLETE',flush=True)

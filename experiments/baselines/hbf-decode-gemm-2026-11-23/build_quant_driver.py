from pathlib import Path
import subprocess,json
P=Path(__file__).resolve().parent;R=Path('/home/kec23008/hbf-existing-baselines-2026-11-19');E=Path('/home/kec23008/miniconda3/envs/gpu-anns')
s=Path('/home/kec23008/hbf-compute-read-crossover-2026-11-23/rabitq_pool.cu').read_text().replace('#include <fstream>','#include <fstream>\n#include <cuda_profiler_api.h>\n#include <cstdlib>')
s=s.replace('std::vector<int64_t> ids(size_t(n)*10);','std::vector<int64_t> ids(size_t(n)*10),all_candidates(size_t(n)*width);')
s=s.replace('auto t=std::chrono::steady_clock::now();cudaMemcpyAsync(dq.data_handle()', 'if(getenv("PROFILE")&&rep==1&&lo==0)cudaProfilerStart();\n    auto t=std::chrono::steady_clock::now();cudaMemcpyAsync(dq.data_handle()')
s=s.replace('if(rep)times<<rep', 'if(rep==3)std::copy(candidate.begin(),candidate.end(),all_candidates.begin()+size_t(lo)*width);\n    if(getenv("PROFILE")&&rep==1&&lo+B==2048)cudaProfilerStop();\n    if(rep)times<<rep')
s=s.replace('size_t freeb;cudaMemGetInfo', 'std::ofstream fc(stem+".candidates.i64",std::ios::binary);fc.write((char*)all_candidates.data(),all_candidates.size()*8);\n   size_t freeb;cudaMemGetInfo')
(P/'quant_driver.cu').write_text(s)
cmd=[str(E/'bin/nvcc'),'-std=c++17','-O3','-arch=sm_86','--extended-lambda','--expt-relaxed-constexpr','-Xcompiler=-fopenmp','-DLIBCUDACXX_ENABLE_EXPERIMENTAL_MEMORY_RESOURCE','-I'+str(R/'author-cuvs/cpp/include'),'-I'+str(E/'include/rapids'),'-I'+str(E/'include'),'-include',str(R/'raft_compat.hpp'),str(P/'quant_driver.cu'),'-L/home/kec23008/hbf-compute-read-crossover-2026-11-23/cached','-lauthor_rabitq','-L'+str(E/'lib'),'-lcuvs','-lraft','-lrmm','-lrapids_logger','-lcublas','-lcublasLt','-lcusolver','-lcusparse','-Xlinker','-rpath','-Xlinker','/home/kec23008/hbf-compute-read-crossover-2026-11-23/cached:'+str(E/'lib'),'-o',str(P/'quant_driver')]
(P/'build_quant_commands.json').write_text(json.dumps(cmd,indent=2));subprocess.run(cmd,check=True)

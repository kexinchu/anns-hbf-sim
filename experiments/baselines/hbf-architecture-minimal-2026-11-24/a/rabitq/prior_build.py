from pathlib import Path
import subprocess
R=Path('/home/kec23008/hbf-existing-baselines-2026-11-19');P=Path('/home/kec23008/hbf-compute-read-crossover-2026-11-23');E=Path('/home/kec23008/miniconda3/envs/gpu-anns')
s=(R/'rabitq_driver.cu').read_text();s=s.replace('#include <rmm/mr/statistics_resource_adaptor.hpp>','#include <rmm/mr/statistics_resource_adaptor.hpp>\n#include <rmm/mr/pool_memory_resource.hpp>')
s=s.replace('rmm::mr::statistics_resource_adaptor<decltype(limited)> stats(&limited);','rmm::mr::pool_memory_resource<decltype(limited)> pool(&limited,limit,limit);\n rmm::mr::statistics_resource_adaptor<decltype(pool)> stats(&pool);')
(P/'rabitq_pool.cu').write_text(s)
cmd=[str(E/'bin/nvcc'),'-std=c++17','-O3','-arch=sm_86','--extended-lambda','--expt-relaxed-constexpr','-Xcompiler=-fopenmp','-DLIBCUDACXX_ENABLE_EXPERIMENTAL_MEMORY_RESOURCE','-I'+str(R/'author-cuvs/cpp/include'),'-I'+str(E/'include/rapids'),'-I'+str(E/'include'),'-include',str(R/'raft_compat.hpp'),str(P/'rabitq_pool.cu'),'-L'+str(R/'build'),'-lauthor_rabitq','-L'+str(E/'lib'),'-lcuvs','-lraft','-lrmm','-lrapids_logger','-lcublas','-lcublasLt','-lcusolver','-lcusparse','-Xlinker','-rpath','-Xlinker',str(R/'build')+':'+str(E/'lib'),'-o',str(P/'rabitq_pool')]
subprocess.run(cmd,check=True)

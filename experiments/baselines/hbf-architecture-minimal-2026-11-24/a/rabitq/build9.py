from pathlib import Path
import subprocess
R=Path("/home/kec23008/hbf-existing-baselines-2026-11-19");P=Path(__file__).parent;E=Path("/home/kec23008/miniconda3/envs/gpu-anns")
cmd=[str(E/'bin/nvcc'),'-std=c++17','-O3','-arch=sm_86','--extended-lambda','--expt-relaxed-constexpr','-Xcompiler=-fopenmp','-DLIBCUDACXX_ENABLE_EXPERIMENTAL_MEMORY_RESOURCE','-I'+str(R/'author-cuvs/cpp/include'),'-I'+str(E/'include/rapids'),'-I'+str(E/'include'),'-include',str(R/'raft_compat.hpp'),str(P/'rabitq_ninebit.cu'),'-L'+str(R/'build'),'-lauthor_rabitq','-L'+str(E/'lib'),'-lcuvs','-lraft','-lrmm','-lrapids_logger','-lcublas','-lcublasLt','-lcusolver','-lcusparse','-Xlinker','-rpath','-Xlinker',str(R/'build')+':'+str(E/'lib'),'-o',str(P/'rabitq_ninebit')]
subprocess.run(cmd,check=True)

from pathlib import Path
import subprocess,json,hashlib
p=Path(__file__).resolve().parent
r=Path('/home/kec23008/hbf-existing-baselines-2026-11-19')
e=Path('/home/kec23008/miniconda3/envs/gpu-anns')
cmd=[str(e/'bin/nvcc'),'-std=c++17','-O3','-arch=sm_86','--extended-lambda','--expt-relaxed-constexpr','-Xcompiler=-fopenmp','-DLIBCUDACXX_ENABLE_EXPERIMENTAL_MEMORY_RESOURCE','-I'+str(r/'author-cuvs/cpp/include'),'-I'+str(e/'include/rapids'),'-I'+str(e/'include'),'-include',str(r/'raft_compat.hpp'),str(p/'driver.cu'),'-L'+str(r/'build'),'-lauthor_rabitq','-L'+str(e/'lib'),'-lcuvs','-lraft','-lrmm','-lrapids_logger','-lcublas','-lcublasLt','-lcusolver','-lcusparse','-Xlinker','-rpath','-Xlinker',str(r/'build')+':'+str(e/'lib'),'-o',str(p/'driver')]
subprocess.run(cmd,check=True)
(p/'build.json').write_text(json.dumps(dict(command=cmd,source_sha256=hashlib.sha256((p/'driver.cu').read_bytes()).hexdigest(),binary_sha256=hashlib.sha256((p/'driver').read_bytes()).hexdigest()),indent=2))

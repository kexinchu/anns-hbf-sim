from pathlib import Path
import subprocess,json
P=Path(__file__).resolve().parent;E=Path('/home/kec23008/miniconda3/envs/gpu-anns')
commands=[]
for src in ['decoded_gemm','decoded_tensor','decoded_select','selection_api']:
 cmd=[str(E/'bin/nvcc'),'-std=c++17','-DLIBCUDACXX_ENABLE_EXPERIMENTAL_MEMORY_RESOURCE','-O3','-arch=sm_86','--extended-lambda','--expt-relaxed-constexpr','-Xcompiler=-fPIC,-fopenmp','-shared','-I/home/kec23008/third_party/cutlass-v3.9.2/include','-I'+str(E/'include/rapids'),'-I'+str(E/'include'),str(P/(src+'.cu')),'-o',str(P/('lib'+src+'.so')),'-L'+str(E/'lib'),'-lcuvs','-lraft','-lrmm','-lrapids_logger','-Xlinker','-rpath','-Xlinker',str(E/'lib')]
 commands.append(cmd);subprocess.run(cmd,check=True);print('BUILT',src,flush=True)
(P/'build_commands.json').write_text(json.dumps(commands,indent=2))

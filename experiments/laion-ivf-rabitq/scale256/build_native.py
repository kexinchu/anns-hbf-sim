import shlex,subprocess
from pathlib import Path
p=Path('build/laion-ivf/strict256')
src=Path('experiments/laion-ivf-rabitq/native.cpp').read_text().replace('128ull << 20, 2ull << 30','3000ull << 20, 3600ull << 20')
(p/'serve.cpp').write_text(src)
obj=Path('/home/kexin/gpu-rabitq-feedback-20261119/obj')
flags=shlex.split((obj/'ivf_rabitq.cmd').read_text())
start=next(i for i,s in enumerate(flags) if s.startswith('-D'))
subprocess.run(['g++','-std=c++20','-O3','-fPIC',*flags[start:flags.index('-c')],'-c',p/'serve.cpp','-o',p/'serve.o'],check=True)
link=shlex.split(Path('/home/kexin/GPU-CPU-ANNS/external/build_ivf_rabitq/CMakeFiles/ivf_rabitq_10m.dir/link.txt').read_text())
libs=link[link.index('-o')+2:]
blas=next(Path(x) for x in libs if x.endswith('/libcublas.so.12'))
subprocess.run(['g++','-shared','-fopenmp',*[str(x) for x in sorted(obj.glob('*.o')) if x.name not in ('main.o','searcher_gpu_quantize_query.o')],'build/laion-ivf/ivf-precision-v1/int8-dp4a/query_256.o',p/'serve.o','-o',p/'serve.so',*libs,blas.with_name('libcublasLt.so.12')],check=True)

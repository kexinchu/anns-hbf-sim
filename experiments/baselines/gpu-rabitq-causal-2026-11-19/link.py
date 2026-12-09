exec(open('build.py').read().split('files=list')[0])
flags2=['-std=c++20','-O3']+defs+inc
subprocess.run(['/usr/bin/c++']+flags2+['-c','main.cpp','-o','obj/main.o'],check=True)
link=shlex.split((old/'link.txt').read_text());libs=link[link.index('-o')+2:]
import os
objects=list(map(str,(root/'obj').glob('*.o')))
if os.getenv('ORIGINAL'): objects=[str(root/'query_original.o') if x.endswith('/searcher_gpu_quantize_query.o') else x for x in objects]
subprocess.run(['/usr/bin/c++','-fopenmp',*objects,'-o','bench_original' if os.getenv('ORIGINAL') else 'bench',*libs,'/home/kexin/GPU-CPU-ANNS/.venv/lib/python3.12/site-packages/nvidia/cublas/lib/libcublasLt.so.12'],check=True)
print('LINK_OK')

from pathlib import Path
import subprocess,shlex,concurrent.futures,time
root=Path('/home/kexin/gpu-rabitq-feedback-20261119'); src=root/'upstream/cpp'; old=Path('/home/kexin/GPU-CPU-ANNS/external/build_ivf_rabitq/CMakeFiles/ivf_rabitq_10m.dir'); flags=(old/'flags.make').read_text(); nvcc='/home/kexin/GPU-CPU-ANNS/external/toolchain/cuda_nvcc-linux-x86_64-12.9.86-archive/bin/nvcc'
def line(k): return shlex.split(next(l.split('=',1)[1] for l in flags.splitlines() if l.startswith(k+' =')))
inc=['-I'+str(src/'include')]+line('CXX_INCLUDES'); defs=line('CXX_DEFINES')
files=list((src/'src/neighbors/ivf_rabitq').rglob('*.cu'))+[src/'src/neighbors/ivf_rabitq.cu']
(root/'obj').mkdir(exist_ok=True)
def compile(f):
 o=root/'obj'/(f.stem+'.o'); log=root/'obj'/(f.stem+'.log')
 if o.exists() and o.stat().st_mtime>f.stat().st_mtime:return 0
 cmd=[nvcc,'-std=c++20','-O3','-arch=sm_89','--expt-relaxed-constexpr','--extended-lambda','-Xcompiler=-fPIC']+defs+inc+['-c',str(f),'-o',str(o)]
 (root/'obj'/(f.stem+'.cmd')).write_text(shlex.join(cmd))
 with log.open('w') as out:r=subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT)
 print(f.name,r.returncode,flush=True)
 if r.returncode:print(log.read_text()[-5000:],flush=True)
 return r.returncode
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex: codes=list(ex.map(compile,files))
print('CODES',codes,flush=True)

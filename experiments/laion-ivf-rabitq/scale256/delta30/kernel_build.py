"""Relink pinned native IVF objects, changing one CUDA launch in the short-score TU."""
import os
from pathlib import Path
import subprocess

SRC = Path(__file__).absolute().parent
OUT = Path('build/delta30/kernel').absolute()
ORIG = Path('build/laion-ivf/ivf-precision-v1/int8-dp4a').absolute()
OBJS = Path('/home/kexin/gpu-rabitq-feedback-20261119/obj')
SO = OUT / 'serve_delta.so'

def build(small=False,fast_reset=False):
    so=OUT/'smoke_delta.so' if small else SO
    if fast_reset:
        so=so.with_stem(so.stem+"_fast")
    OUT.mkdir(parents=True, exist_ok=True)
    old=ORIG/'query_256.o'
    adapter=SRC/'kernel_adapter.cpp'
    if so.exists() and so.stat().st_mtime_ns > max(x.stat().st_mtime_ns for x in [old,adapter,Path(__file__)]):
        return so
    obj=OUT/'query_delta.o'
    stub=next(line.split()[-1] for line in subprocess.check_output(['nm',str(old)],text=True).splitlines()
              if '31computeInnerProductsWithBitwiseILb0E' in line and ' W ' in line)
    subprocess.run(['objcopy','--redefine-sym',stub+'=delta_short_stub','--globalize-symbol','delta_short_stub',
                    '--redefine-sym','cudaLaunchKernel=delta_launch',old,obj],check=True)
    assert ' W delta_short_stub' in subprocess.check_output(['nm',str(obj)],text=True)
    libs=os.environ['LD_LIBRARY_PATH'].split(':')
    def library(name):
        return next(Path(p)/name for p in libs if (Path(p)/name).exists())
    args=[library(x) for x in ('libcuvs.so','librmm.so','librapids_logger.so','libcusolver.so.11',
                                'libcublas.so.12','libcublasLt.so.12','libcudart.so.12')]
    out=so.with_suffix('.tmp.so')
    subprocess.run(['g++',*(['-DFAST_RESET'] if fast_reset else []),'-std=c++17','-O3','-fPIC','-fopenmp','-shared',adapter,
                    *[x for x in sorted(OBJS.glob('*.o')) if x.name not in ('main.o','searcher_gpu_quantize_query.o')],
                    obj,(ORIG/'native.o' if small else 'build/laion-ivf/strict256/serve.o'),'-o',out,*args,'-lcuda','-Wl,-z,defs'],check=True)
    out.replace(so)
    return so

if __name__=='__main__':
    print(build())

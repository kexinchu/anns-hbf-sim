"""Compile two diagnostic controls around the exact same submission loop."""
from pathlib import Path
import hashlib,json,os,shlex,subprocess,sys
raw=Path(sys.argv[1])
tool=Path('build/delta30/kernel/toolchain').resolve()
crt=Path(os.environ['CUDA_PATH'])
src=Path(__file__).with_name('bang_plan.cu')
lib=crt/'lib/libcudart.so.12'
text=src.read_text()
for mode in ['dispatch','compact']:
    source=raw/(mode+'.cu')
    if mode=='dispatch':
        start=text.index('    __shared__ u64 keys')
        end=text.index('\n}\n\n#define CK',start)
        # Same launch geometry and reset cost, one observable store.
        body='    if(!threadIdx.x) *num=width;'
        variant=text[:start]+body+text[end:]
    else:
        # Same address sorting and warp compaction without online history.
        # This control counts all same-wave leaders as fresh and is not valid
        # for recall or performance attribution as a standalone retrieval path.
        start=text.index('    bool fresh=false;')
        end=text.index('    u32 votes=',start)
        variant=text[:start]+'    bool fresh=leader;\n'+text[end:]
        variant=variant.replace('        table[ix].slot=base+rank;','')
        start=variant.index('        // Every duplicate')
        end=variant.index('\n    }\n}',start)
        variant=variant[:start]+'        owner[q]=3*(base+rank)+(id%3);'+variant[end:]
    source.write_text(variant)
    commands=[
        [tool/'bin/nvcc','-c','-O3','-std=c++17','-arch=sm_89','-Xcompiler','-fPIC',
         '--ptxas-options=-v','-I'+str(crt/'include'),source,'-o',raw/(mode+'.o')],
        ['g++','-shared',raw/(mode+'.o'),lib,'-Wl,-rpath,'+str(lib.parent),'-o',raw/(mode+'.so')]]
    for cmd in commands:
        print(shlex.join(map(str,cmd)),flush=True)
        subprocess.run(cmd,check=True)

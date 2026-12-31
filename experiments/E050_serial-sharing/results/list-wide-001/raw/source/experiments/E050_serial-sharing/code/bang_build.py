"""Build only the reviewed online planner. Run from the project root."""
from pathlib import Path
import hashlib,json,os,shlex,subprocess,sys
raw=Path(sys.argv[1])
tool=Path('build/delta30/kernel/toolchain').resolve()
crt=Path(os.environ['CUDA_PATH'])
src=Path(__file__).with_name('bang_plan.cu')
lib=crt/'lib/libcudart.so.12'
commands=[
    [tool/'bin/nvcc','-c','-O3','-std=c++17','-arch=sm_89','-Xcompiler','-fPIC',
     '--ptxas-options=-v','-I'+str(crt/'include'),src,'-o',raw/'planner.o'],
    ['g++','-shared',raw/'planner.o',lib,'-Wl,-rpath,'+str(lib.parent),'-o',raw/'planner.so']]
for cmd in commands:
    print(shlex.join(map(str,cmd)),flush=True)
    subprocess.run(cmd,check=True)
(raw/'build.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [src,tool/'bin/nvcc',lib,raw/'planner.so']},indent=2))

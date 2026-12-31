"""Generate a single 128-expansion trace and all its ordered answer prefixes."""
from pathlib import Path
import json,shlex,subprocess,sys
import numpy as np
out=Path(sys.argv[1])
ace=Path('build/tier30/graph/ace')
meta={}
for name,shape,dt in [('dataset_mapping',(30000000,),'<u4'),('cagra_graph',(30000000,64),'<u4'),('reordered_dataset',(30000000,512),'<e2')]:
    p=ace/(name+'.npy')
    with p.open('rb') as f:
        import ast
        assert f.read(8)==b'\x93NUMPY\x01\x00'
        header=ast.literal_eval(f.read(int.from_bytes(f.read(2),'little')).decode().strip())
        assert f.tell()==128 and not header['fortran_order'] and header['descr']==dt and header['shape']==shape
    st=p.stat()
    meta[str(p)]=dict(size=st.st_size,mtime_ns=st.st_mtime_ns,header=header)
q=np.load('build/laion-ivf/graph-v1/query.npy')
assert q.dtype==np.float32 and q.shape==(4096,512) and q.flags.c_contiguous
assert Path('build/tier30/graph/test.queries').read_bytes()[8:]==q[:1024].tobytes()
(out/'inputs.json').write_text(json.dumps(meta,indent=2)+'\n')
compile_cmd=['g++','-std=c++17','-Wall','-Wextra','-O3','-mavx2','-mf16c','-ffp-contract=off',str(Path(__file__).with_name('cagra_search.cpp')),'-o',str(out/'decisions')]
print(shlex.join(compile_cmd),flush=True)
subprocess.run(compile_cmd,check=True)
subprocess.run([str(out/'decisions'),str(out)],check=True)

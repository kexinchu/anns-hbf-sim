from pathlib import Path
import sys,json,subprocess,ctypes
import numpy as np
E=Path(__file__).resolve().parents[1]
out=Path(sys.argv[1])
refs=E/'results'/sys.argv[2]/'raw'
groups=json.loads((refs/'summary.json').read_text())['groups']
def compile(name,src):
    so=out/(name+'.so')
    subprocess.run(['g++','-O3','-fPIC','-std=c++17','-shared',str(src),'-o',str(so)],check=True)
    return ctypes.CDLL(str(so.resolve()))
iso=compile('order',E/'code/order.cpp').isolated
iso.restype=ctypes.c_int64
check=compile('e016',E.parent/'E016_batch-flow/code/media.cpp').replay
check.restype=ctypes.c_double
args=[ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p]
iso.argtypes=check.argtypes=args
for B,rid in [(48,'edge-001'),(64,'gpu-001')]:
    src=E.parent/'E016_batch-flow/results'/rid/'raw'
    d=np.load(src/'trace.npz')['data'].astype('i8')
    pages=np.memmap(src/'pages.i32','i4','r')
    n=0
    for row in groups[str(B)]['batches']:
        i=row['i'];a=d[i,20];m=d[i,13];p=pages[a:a+m]
        order=np.empty(m,'i4');t=iso(m,p.ctypes.data,order.ctypes.data)
        assert order.min()>=0 and order.max()<m and np.bincount(order).max()==1
        if row['lo'] in (0,B) and row['rep']==0:
            zero=np.zeros(m)
            assert round(check(m,p.ctypes.data,zero.ctypes.data)*3e9)==t
        order.tofile(out/f'{B}_{i}.i32')
        n+=m
    print('isolated permutation',B,n,flush=True)

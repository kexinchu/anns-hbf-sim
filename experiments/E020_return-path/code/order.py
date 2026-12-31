from pathlib import Path
import sys,json,subprocess,ctypes,csv
import numpy as np
E=Path(__file__).resolve().parents[1]
out=Path(sys.argv[1])
refs=E/'results'/sys.argv[2]/'raw'
src=E.parent/'E016_batch-flow/results/gpu-001/raw'
d=np.load(src/'trace.npz')['data'].astype('i8')
pages=np.memmap(src/'pages.i32','i4','r')
so=out/'order.so'
subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(E/'code/order.cpp'),'-o',str(so)],check=True)
sim=ctypes.CDLL(str(so.resolve())).isolated
sim.restype=ctypes.c_int64
sim.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*3+[ctypes.c_int]
with (out/'timing.csv').open('x') as f:
    w=csv.writer(f);w.writerow('i n selected full_ticks mask_ticks'.split())
    for b in json.loads((refs/'summary.json').read_text())['batches']:
        i=b['i'];n=b['n'];a=d[i,20]
        mask=np.fromfile(refs/f'{i}.mask.u8','u1')
        assert len(mask)==n and mask.min()>0 and mask.max()<16
        perm=np.empty(n,'i4')
        args=n,pages[a:a+n].ctypes.data,mask.ctypes.data,perm.ctypes.data
        t0=sim(*args,1);t1=sim(*args,0)
        assert perm.min()==0 and perm.max()==n-1 and np.bincount(perm).max()==1
        perm.tofile(out/f'{i}.i32')
        w.writerow([i,n,b['distinct'],t0,t1])
print('32 isolated batches, full and masked')

"""T073. Shared read-only archive access. No production E025 code imports."""
import csv,ctypes as ct,hashlib,json,os,subprocess,sys,tempfile
from functools import lru_cache
from pathlib import Path
import numpy as np
V=Path(__file__).resolve().parent
E=V.parent
ROOT=E.parents[1]
def exp(n):return next(E.parent.glob(f'E{n:03d}_*'))
def raw(name):return E/'results'/name/'raw'
def read(p):return json.loads(p.read_text())
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def digest(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
@lru_cache(None)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
@lru_cache(None)
def guard(p):
    j=read(p.parent.parent/'run.json')
    assert j['status']=='completed' and j['exit_code']==0
    assert sha(p)==j['raw_sha256'][str(p.relative_to(ROOT))],p
    return p
def lib(src):
    with tempfile.TemporaryDirectory(dir=V) as tmp:
        target=Path(tmp)/'audit.so'
        subprocess.run(['g++','-std=c++17','-march=native','-O3','-fPIC','-shared',str(src),'-o',str(target)],check=True,
                       env={**os.environ,'TMPDIR':tmp})
        return ct.CDLL(str(target))
A=exp(23)/'verification'
BASE=exp(22)/'results/parallel-001/raw'
FIX=exp(16)/'results/gpu-001/raw'
INDEX=exp(23)/'results/index-003/raw'
S=ROOT/'build/tier30/spann'
DB=ROOT/'build/laion-ivf/scale/data'
N=30_000_000
C=524288
trace=np.load(guard(FIX/'trace.npz'))['data'].astype('i8')
ix=np.flatnonzero((trace[:,2]==64)&(trace[:,3]==0))
ix=ix[np.lexsort((trace[ix,1],trace[ix,0]))]
assert list(trace[ix,0]*1024+trace[ix,1])==list(range(0,2048,64))
pg=np.memmap(FIX/'pages.i32','<i4','r')
cuts=np.r_[0,np.cumsum(trace[ix,13])]
assert cuts[-1]==31_143_678 and np.all(np.diff(cuts)>C) and np.all(np.diff(cuts)<=2*C)
def pages(i):
    start=trace[i,20]
    return pg[start:start+trace[i,13]]
def same(r,**kwargs):
    for k,x in kwargs.items():assert np.isclose(float(r[k]),x,rtol=1e-12,atol=2.e-9),(k,r[k],x)
modes=['base','owners','box','fine','box_normal','fine_normal']
if (E/'configs/grid.json').exists():assert read(E/'configs/grid.json')['modes']==modes
@lru_cache(None)
def slots(gpu):
    data=[np.memmap(guard(gpu/k),t,'r').reshape(len(modes),-1)
        for k,t in [('masks.u8','u1'),('refs.u16','<u2')]]
    assert all(x.shape==(len(modes),cuts[-1]) for x in data)
    return data
def key(r):return (r['ref_run'],r['mode'],r['case'])
def capacity(mode):
    if mode=='base':return 0,0
    size={'box':192,'fine':224,'owners':0}[mode.split('_')[0]]
    return (N//4*size+96*512*4 if size else 0), 2*(2*C*32+2240*4096*4+64*96*4)+(2<<20)

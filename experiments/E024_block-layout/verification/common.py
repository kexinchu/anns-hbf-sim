"""T069. Shared read-only archive access. No production E024 code imports."""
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
P=(1,2,4,8,16,32,64)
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
@lru_cache(None)
def page_map():
    paths=read(V/'layout.json')
    p=V/'perm.i32'
    assert sha(p)==paths['perm_sha256']
    return np.memmap(p,'<i4','r')
@lru_cache(None)
def active(layout,b):
    pp=pages(ix[b])
    if layout=='old':return pp
    assert layout=='new'
    return np.sort(page_map()[pp])
def same(r,**kwargs):
    for k,x in kwargs.items():assert np.isclose(float(r[k]),x,rtol=1e-12,atol=2.e-9),(k,r[k],x)
modes=[f'{layout}_{p}' for layout in ('old','new') for p in (0,*P)]
assert read(E/'configs/grid.json')['modes']==modes
@lru_cache(None)
def slots(gpu):
    data=[np.memmap(guard(gpu/k),t,'r').reshape(len(modes),-1)
        for k,t in [('masks.u8','u1'),('refs.u16','<u2')]]
    assert all(x.shape==(16,cuts[-1]) for x in data)
    return data
def key(r):return (r['ref_run'],r['mode'],r['case'])
def capacity(mode):
    name,size=mode.split('_');groups=read(V/'layout.json')['groups'][name]
    if size=='0':return 0,0
    return int(groups[size])*20+2*82_527_928+16*111_727,2*2240*4096*4+(2<<20)

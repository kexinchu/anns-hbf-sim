"""Algorithmic checks for the clock. Not timing measurements."""
import tempfile,subprocess as sp,ctypes as ct
from pathlib import Path
import numpy as np
e=Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as d:
    so=d+'/clock.so'
    sp.run(['g++','-std=c++17','-Wall','-Wextra','-O2','-fPIC','-shared',str(e/'code/clock.cpp'),'-o',so],check=True)
    lib=ct.CDLL(so)
f=lib.run
f.restype=None
f.argtypes=4*[ct.c_int]+[ct.c_double]+9*[ct.c_void_p]
N=524288+1027
p=np.arange(N,dtype='<i4')
r=np.ones(N,dtype='<u2')
m=np.full(N,2,'u1')
meta=np.array([[1,N,N,0,.01,0,0,0,0,0]],'f8')
work=np.array([[0,.03,.03,0,0,0,524288],[0,.02,.02,0,0,0,1027]],'f8')
def run(g,slots,kind,fee):
    log=np.zeros(24);stat=np.zeros(8)
    keep=m.copy();rc=r.copy()
    if kind==0:keep.fill(0);rc.fill(0)
    if kind==2:keep[::2]=0;rc[::2]=0
    f(1,512,g,slots,fee,*[x.ctypes.data for x in (meta,work,p,m,r,keep,rc,log,stat)])
    n=np.count_nonzero(keep)
    assert log[7]==N and log[9]==n and log[11]==n and log[8]==0
    assert log[12]==log[13]==(N+n)*512 and log[14]==N*1024 and log[15]==(N+g-1)//g
    assert log[22]>=log[23]>=0 and stat[6]==N+n and stat[0]==log[6]
    assert abs(log[18]-fee*log[15]/1000)<1e-10
    if not slots:assert log[10]==0
    if slots==3:assert log[10]==n
    return log[10]
for kind in (0,1,2):
    for g in (1024,65536,524288):
        h=[int(run(g,s,kind,1)) for s in (0,1,2,3)]
        if g==524288:assert h[2]<=40000+1027
        print(kind,g,h)
assert run(1024,2,1,0)>run(1024,2,1,20)
print('PASS zero, full, sparse suffixes, tail tile, FIFO, ideal, dispatch, arrival order and accounting')

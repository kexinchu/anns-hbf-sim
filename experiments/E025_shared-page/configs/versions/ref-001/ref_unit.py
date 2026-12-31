"""T072. Four synthetic slots, two slabs. Exercise q=63 and multiple lists."""
import ctypes as ct
import numpy as np
import subprocess

def check(temp,cpp,compiler):
    source=(temp/'small.cpp')
    text=cpp.read_text()
    assert text.count('SLAB=524288')==1
    source.write_text(text.replace('SLAB=524288','SLAB=2'))
    so=temp/'small.so'
    subprocess.run(compiler[:-1]+[str(source),'-o',str(so)],check=True)
    lib=ct.CDLL(str(so.resolve()))
    f=lib.evaluate;f.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*17;f.restype=None
    # q0 active head 0 sees all four pages. Head 1 sees r0 and r1 in p0.
    # q63 has tau=0 and head 2: p0r1, p1r0. Simulated codes include
    # exact zero distances at p0r0 and p3r0, distant p1 and p2.
    p=np.arange(4,dtype='i4');pos=np.arange(16,dtype='i4')
    post=np.array([0,4,8,12,0,1,1,4],'i4')
    off=np.array([0,4,6,8],'i4')
    rank=np.zeros((64,35),'u4');rank[0,1]=1;rank[63,0]=2
    active=np.zeros_like(rank,'u1');active[0,:2]=1;active[63,0]=1
    tau=np.full(64,.04,'f4');tau[63]=0
    q=np.zeros((64,512),'f4');basis=np.eye(96,512,dtype='f4')
    code=np.zeros((16,56),'u1');code[:,:48]=0x88
    code[1:12,0]=0x89;code.view('f4')[:,12]=.25
    box=np.zeros((4,2,96),'i1')
    box[0,1,0]=64;box[1:3,:,0]=64
    wins=np.array([1,0,0,1,1,0,0,0],'u1')
    masks=np.zeros((6,4),'u1');refs=np.zeros_like(masks,'u2')
    stats=np.zeros((6,2,3,10),'i8');each=np.zeros((6,64,4),'i8')
    args=[p,p,pos,post,off,rank,active,tau,q,basis,code,box,wins,masks,refs,stats,each]
    f(4,len(post),*[a.ctypes.data for a in args])
    assert masks.tolist()==[[3,1,1,1],[3,1,1,1],[3,0,0,1],[1,0,0,1],[3,1,0,1],[3,1,0,1]]
    assert refs.tolist()==[[4,2,1,1],[4,2,1,1],[4,0,0,1],[2,0,0,1],[4,1,0,1],[3,1,0,1]]
    assert each[0,63].tolist()==[2,2,2,0] and each[5,63].tolist()==[2,2,2,1]
    assert stats[0,0,0].tolist()==[2,3,6,3,4,5,2,2,2,5]
    assert stats[3,0,0].tolist()==[1,1,2,1,1,1,0,1,0,2]

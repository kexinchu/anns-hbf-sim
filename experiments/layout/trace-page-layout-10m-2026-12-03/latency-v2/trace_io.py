from pathlib import Path
import ctypes as C,struct
import numpy as np
P=Path(__file__).resolve().parent
class Exporter:
 def __init__(self,x,g):
  self.x=x;self.g=g;self.lib=C.CDLL(str(P/'trace_engine.so'));self.f=self.lib.search_trace
  self.f.argtypes=[C.c_void_p,C.c_void_p,C.c_uint,C.c_uint,C.c_uint,C.c_void_p,C.c_uint,C.c_void_p,C.c_void_p,C.c_uint,C.c_uint,C.c_uint,C.c_int,C.c_void_p,C.c_void_p,C.c_void_p,C.c_uint,C.c_int,C.c_char_p]
 def run(self,q,layout,L,width,extra,path):
  perm,inv,cap=layout;q=np.ascontiguousarray(q,'f4');a=np.empty(10,'u4');s=np.zeros(6,'f8')
  self.f(self.x.ctypes.data,self.g.ctypes.data,len(self.x),self.x.shape[1],self.g.shape[1],q.ctypes.data,1,perm.ctypes.data,inv.ctypes.data,cap,L,width,int(extra),a.ctypes.data,s.ctypes.data,None,0,1,str(path).encode())
  return a,s

def read_trace(path):
 data=Path(path).read_bytes();off=0
 def get(dtype,count):
  nonlocal off
  a=np.frombuffer(data,dtype=dtype,count=count,offset=off).copy();off+=a.nbytes;return a
 def word():return int(get('<u4',1)[0])
 def vec():return get('<u4',word())
 assert word()==0x50474132
 n,d,degree,L,width,extra=[word() for _ in range(6)];waves=[]
 while word():
  parents,required,fresh,ids=[vec() for _ in range(4)];demand=word();scores=get('<f4',len(ids));nav=vec();waves.append(dict(parents=parents,required=required,fresh=fresh,ids=ids,demand=demand,scores=scores,nav=nav))
 ans=get('<u4',10);stats=get('<f8',6);assert off==len(data)
 return dict(n=n,d=d,degree=degree,L=L,width=width,extra=extra,waves=waves,answers=ans,stats=stats)

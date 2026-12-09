from pathlib import Path
import numpy as np,ctypes as C,json,time,resource,hashlib
D=Path(__file__).resolve().parent;P=D.parent
lib=C.CDLL(str(D/'build.so'));lib.build.argtypes=[C.c_void_p,C.c_void_p,C.c_uint,C.c_uint,C.c_uint,C.c_int,C.c_void_p,C.c_void_p,C.c_void_p]
def run(x,g,mode):
 p=np.empty(len(x),'u4');i=p.copy();st=np.zeros(10,'u8');lib.build(x.ctypes.data,g.ctypes.data,len(x),x.shape[1],g.shape[1],mode,p.ctypes.data,i.ctypes.data,st.ctypes.data);assert np.array_equal(i[p],np.arange(len(x),dtype='u4'));return p,i,st

def ref(x,g,mode):
 n=len(x);deg=g.shape[1];used=set();p=[]
 def ip(a,b):return float(np.dot(x[a].astype('f8'),x[b].astype('f8')))
 def add(v):p.append(v);used.add(v)
 for a in range(n):
  if a in used:continue
  add(a)
  if len(p)==n:break
  na=set(map(int,g[a]))-{a};tau=min([ip(a,v) for v in na],default=float('inf'));av=sorted(((-ip(a,v),v) for v in na if v not in used));b=av[0][1] if av else None;d=av[1][1] if len(av)>1 else None
  if b is not None:add(b)
  if b is not None and len(p)<n and len(p)%3:
   c=d
   if mode:
    covered=na|set(map(int,g[b]))|{a,b}
    def gain(v):return sum(ip(a,w)>=tau for w in set(map(int,g[v]))-covered-{v})
    old=gain(d) if d is not None else 0;best=old;score=ip(a,d) if d is not None else -float('inf')
    cs={int(g[int(g[a,i*deg//4]),j*deg//4]) for i in range(4) for j in range(4)}-used
    for v in sorted(cs):
     if v==d or ip(a,v)<tau:continue
     value=gain(v);ss=ip(a,v)
     if value>old and (value>best or (value==best and (ss>score or (ss==score and (c is None or v<c))))):c=v;best=value;score=ss
   if c is not None:add(c)
  while len(p)<n and len(p)%3:add(next(v for v in range(n) if v not in used))
 return np.array(p,'u4')
rng=np.random.default_rng(20261211)
for n in [2,3,4,17,64,127]:
 x=rng.normal(size=(n,9)).astype('f4');g=rng.integers(0,n,size=(n,8),dtype='u4')
 for mode in [0,1]:assert np.array_equal(run(x,g,mode)[0],ref(x,g,mode))
m=json.loads((P/'inputs.json').read_text());x=np.memmap(m['base'],'f4',mode='r',shape=(25000000,200))[:m['N']];g=np.memmap(m['graph'],'u4',mode='r',shape=(m['N'],64));rows=[]
for mode,name in [(0,'local'),(1,'rule')]:
 t=time.monotonic();p,i,st=run(x,g,mode);secs=time.monotonic()-t;np.savez(D/('layout_'+name+'.npz'),perm=p,inv=i);r=dict(layout=name,seconds=secs,stats=dict(zip(['pages','local_pairs','candidates','qualified','exit_pages','sum_gain','old_gain','new_gain','fallback_slots','dot_products'],map(int,st))),sha256=hashlib.sha256((D/('layout_'+name+'.npz')).read_bytes()).hexdigest());rows.append(r);print(json.dumps(r),flush=True)
out=dict(rows=rows,synthetic_reference_checks=12,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
(D/'build_summary.json').write_text(json.dumps(out,indent=2))

from pathlib import Path
import ctypes as C,json,subprocess
p=Path(__file__).parent;probe=C.CDLL(str(p/'libattribute_probe.so')).probe;probe.argtypes=[C.c_void_p,C.c_int,C.c_int,C.POINTER(C.c_int),C.c_void_p,C.c_void_p]
rows=[]
for resource,name in enumerate(('libcutlass_smalln.so','libcutlass_smalln_resources.so')):
 lib=C.CDLL(str(p/name))
 symbols={line.split()[-1]:int(line.split()[0],16) for line in subprocess.check_output(['nm',str(p/name)],text=True).splitlines() if len(line.split())==3}
 base=C.cast(lib.launch,C.c_void_p).value-symbols['launch'];setter=base+symbols['cudaFuncSetAttribute'];getter=base+symbols['cudaFuncGetAttributes']
 for cfg,(m,n,wm,wn) in enumerate(((8,128,8,64),(16,128,8,64),(32,128,16,64),(64,128,32,64),(32,256,16,64),(64,256,32,64))):
  for fuse in (0,1):
   symbol=f'_Z15cutlass_groupedILi{m}ELi{n}ELi{wm}ELi{wn}ELb{fuse}EEv4Args';fn=getattr(lib,symbol);a=(C.c_int*10)();probe(C.cast(fn,C.c_void_p),cfg,resource,a,setter,getter)
   r=dict(library=name,cfg=cfg,fused=fuse,symbol=symbol,**dict(zip(('requested_dynamic_shared','dynamic_shared_status','carveout_status','get_attributes_status','num_regs','static_shared_bytes','max_dynamic_shared_bytes','preferred_carveout','max_threads_per_block','local_bytes'),a)));rows.append(r)
   assert a[1]==0 and a[2]==0 and a[3]==0,r
(p/'attributes.json').write_text(json.dumps(dict(scope='Queries kernel host symbols in ORIGINAL measured shared libraries through cudaFuncGetAttributes; independently sets exact original requested attributes and checks statuses. No benchmark.',rows=rows),indent=2));print(json.dumps(rows,indent=2))

import socket,hashlib,json
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
P=Path(__file__).resolve().parent
N=P.parent/'hbf-native-audit-2026-11-23'
s=(N/'integrated.py').read_text()
(P/'original_integrated.py.txt').write_text(s)
s=s.replace("P=Path(__file__).resolve().parent;D=P.parent/'hbf-outofcore-2026-11-20'",f"P=Path({str(N)!r});OUT=Path({str(P)!r});D=P.parent/'hbf-outofcore-2026-11-20'")
old=' return addr,frags,unique,nh,nu,cuts,fragment_cuts,self.ms(a,b),(time.perf_counter_ns()-wall)/1e6'
new=''' result=(addr,frags,unique,nh,nu,cuts,fragment_cuts,self.ms(a,b),(time.perf_counter_ns()-wall)/1e6)
 if getattr(self,'capture_trace',False):
  target=OUT/'traces'/f'B{B}_{start}'
  cp.asnumpy(unique).astype('<u4').tofile(str(target)+'.bin')
  Path(str(target)+'.json').write_text(json.dumps(dict(B=B,start=start,nhit=nh,npages=nu,cuts=cuts.tolist())))
 return result'''
assert old in s;s=s.replace(old,new)
s=s.replace("out=P/'integrated';out.mkdir(exist_ok=False);rows=[]", "out=OUT/'integrated';out.mkdir(exist_ok=False);(OUT/'traces').mkdir(exist_ok=False);rows=[]")
s=s.replace('for rep in (0,1):','engine.capture_trace=True\nfor rep in (0,):')
s=s.replace("engine.answer_tag='cpp_warm_'","engine.answer_tag='sense_warm_'")
s=s.replace("engine.answer_tag=f'cpp_r{rep}_'","engine.answer_tag=f'sense_r{rep}_'")
(P/'run_gpu.py').write_text(s)
(P/'provenance.json').write_text(json.dumps(dict(original_driver_sha256=hashlib.sha256((N/'integrated.py').read_bytes()).hexdigest(),new_driver_sha256=hashlib.sha256(s.encode()).hexdigest(),scope='New full4096 GPU pass with compiled producer/grouping. Trace capture occurs outside stage timing. Fixed old candidates, recall, actual8GiB raw budget. HBF model executed separately.'),indent=2))

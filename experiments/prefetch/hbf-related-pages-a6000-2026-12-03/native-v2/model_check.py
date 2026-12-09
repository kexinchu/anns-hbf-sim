import ctypes as c,random,json
from pathlib import Path
from analyze import pipeline_reference as pipeline
p=Path(__file__).resolve().parent
lib=c.CDLL(str(p/'libhbf_model.so'));fn=lib.hbf_span
fn.argtypes=[c.POINTER(c.c_uint32),c.c_int,c.POINTER(c.c_int),c.POINTER(c.c_double),c.c_int,c.c_int,c.c_double,c.c_double,c.c_int,c.c_int];fn.restype=c.c_double
rng=random.Random(20261203);checks=0
for _ in range(100):
 n=rng.randint(1,100);tile=rng.choice([0,4,16,32]);chunk=tile or n;pages=rng.sample(range(20000),n);sizes=[min(chunk,n-i) for i in range(0,n,chunk)];comp=[rng.uniform(1,30) for _ in sizes]
 lat=rng.choice([3.,20.,50.]);bw=rng.choice([1.,100.,3000.]);qd=rng.choice([1,4,32,256]);banks=rng.choice([1,8,512]);rr={'pages':pages,'parts':[dict(n=n,compute_us=g) for n,g in zip(sizes,comp)]}
 py=pipeline(rr,tile,lat,bw,qd,banks)[0];native=fn((c.c_uint32*n)(*pages),n,(c.c_int*len(sizes))(*sizes),(c.c_double*len(comp))(*comp),len(comp),2 if tile else 1,lat,bw,qd,banks)
 assert abs(py-native)<1e-8,(py,native);checks+=1
# Independent hand-derived timelines: 4 pages, per-page10us compute,20us media.
tx=4096/3000000
pages=(c.c_uint32*4)(0,1,2,3);sz=(c.c_int*4)(1,1,1,1);gg=(c.c_double*4)(10,10,10,10)
assert abs(fn(pages,4,sz,gg,4,1,20,3000,8,512)-(120+4*tx))<1e-8
assert abs(fn(pages,4,sz,gg,4,2,20,3000,8,512)-(70+2*tx))<1e-8
assert abs(fn(pages,4,sz,gg,4,2,20,3000,1,512)-(90+4*tx))<1e-8
(p/'model_audit.json').write_text(json.dumps(dict(random_differential_cases=checks,all_equal=True,closed_form_timelines=3,includes_serial_qd_and_bank_cases=True)))
print('model differential checks passed',checks)

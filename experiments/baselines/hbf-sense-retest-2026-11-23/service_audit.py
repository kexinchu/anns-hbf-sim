import socket,json,csv
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
P=Path(__file__).resolve().parent
exec((P/'replay.py').read_text().split('audit=selftest();',1)[0])
# Independent exact makespan formula: independent per-bank channels, unique pages,
# sense slower than transfer. Includes a final transfer after the last sense.
rng=np.random.default_rng(731)
for i in range(100):
 b=int(rng.integers(1,17));n=int(rng.integers(1,300));tr=float(rng.integers(2,31));pages=rng.choice(10000,size=n,replace=False).astype('u4')
 m=Bank(b,tr,b,4096e6*b);got=m.wait(m.submit(pages,0));want=np.bincount(pages%b,minlength=b).max()*tr+1
 assert abs(got-want)<1e-7,(i,got,want);m.close()
(P/'independent_model_audit.json').write_text(json.dumps(dict(passed=True,random_cases=100,reference='max bank page count times sense plus one transfer; independent channel per bank, unique pages, sense>=transfer'),indent=2))
manifest=json.loads((P/'integrated/manifest.json').read_text());rr=[json.loads((P/'integrated'/n).read_text()) for n in manifest['rows']]
out=[]
for b,tr in [(256,12.),(256,20.),(1024,12.),(1024,20.),(4096,12.),(4096,20.)]:
 for B in (64,128,256,512,1024,2048,4096):
  m=Bank(b,tr);clock=0.
  for r in sorted([x for x in rr if x['B']==B],key=lambda x:x['start']):
   meta=json.loads((P/f"traces/B{B}_{r['start']}.json").read_text());pp=np.fromfile(P/f"traces/B{B}_{r['start']}.bin",dtype='<u4');u=r['units'][0];ids={};start=clock
   def submit(k):
    a,z=meta['cuts'][k:k+2];pages=pp[a:z] if u['chunks'][k]['cold_pages'] else np.empty(0,'u4')
    ids[k]=m.submit(pages,clock)
   for k in range(min(2,len(u['chunks']))):submit(k)
   for k in range(len(u['chunks'])):
    clock=max(clock,m.wait(ids[k]))
    if k+2<len(u['chunks']):submit(k+2)
   out.append(dict(B=B,start=r['start'],banks=b,sense_us=tr,io_only_service_ms=(clock-start)/1000))
  m.close();print('SERVICE',b,tr,B,flush=True)
with (P/'io_only_service.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)

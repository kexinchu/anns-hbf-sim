import json,statistics as st,heapq,hashlib
from functools import lru_cache
from pathlib import Path
P=Path(__file__).resolve().parent
bench=json.loads((P/'compute.json').read_text())
rows=json.loads((P/'search.json').read_text())
for r in rows:r.update(L=128,width=1)
rows+=json.loads((P/'controls.json').read_text())
if (P/'wide_related.json').exists():rows+=json.loads((P/'wide_related.json').read_text())
def gpu(p,kind='warm_us'):
 for a,b in zip(bench,bench[1:]):
  if a['pages']<=p<=b['pages']:return a[kind]+(b[kind]-a[kind])*(p-a['pages'])/(b['pages']-a['pages'])
 assert p<=bench[-1]['pages']
 return bench[0][kind]
@lru_cache(maxsize=None)
def read(p,L,bw,qd,banks=512):
 bank=[0.]*banks;slots=[0.]*qd;link=0.
 for k in range(p):
  t=heapq.heappop(slots);b=k%banks;ready=max(t,bank[b])+L;bank[b]=ready
  link=max(link,ready)+4096/(bw*1000);heapq.heappush(slots,link)
 return link
assert abs(read(1,20,3000,256)-(20+4096/3000000))<1e-9
assert read(33,20,3000,32)>=40
assert read(513,20,3000,1024)>=40
assert read(256,20,100,256)>read(256,20,3000,256)
keys=sorted(set((r['L'],r['width'],r['mode'],r['extra']) for r in rows))
summary=[]
for key in keys:
 rr=[r for r in rows if (r['L'],r['width'],r['mode'],r['extra'])==key]
 assert len(rr)==32 and all(not r['capped'] for r in rr)
 for r in rr:
  assert sum(r['round_pages'])==r['pages'] and len(r['round_pages'])==r['rounds']
  assert len(set(r['ids']))==10 and all(0<=v<10000000 for v in r['ids'])
 out=dict(L=key[0],width=key[1],mode=key[2],extra=key[3])
 out.update({k:st.mean(r[k] for r in rr) for k in ['recall','pages','rounds','expanded','scored']})
 out['scenarios']=[]
 out['optimistic_20us_3TB_ms']=st.mean(sum(20+p*4096/3e6+gpu(p) for p in r['round_pages'])/1000 for r in rr)
 out['cold_20us_QD256_ms']=st.mean(sum(read(p,20,3000,256)+gpu(p,'cold_us') for p in r['round_pages'])/1000 for r in rr)
 for latency in [3,10,20,50]:
  for bw in [100,1000,3000]:
   for qd in [32,256]:
    times=[]
    for r in rr:
     io=sum(read(p,latency,bw,qd) for p in r['round_pages'])
     comp=sum(gpu(p) for p in r['round_pages'])
     times.append((io+comp)/1000)
    out['scenarios'].append(dict(latency_us=latency,bw_GBs=bw,qd=qd,screen_ms=st.mean(times)))
 summary.append(out)
(P/'summary.json').write_text(json.dumps(summary,indent=2))
for r in summary:
 s=next(v for v in r['scenarios'] if v['latency_us']==20 and v['bw_GBs']==3000 and v['qd']==256)
 t=next(v for v in r['scenarios'] if v['latency_us']==20 and v['bw_GBs']==3000 and v['qd']==32)
 print(r['L'],r['width'],r['mode'],r['extra'],*[round(r[k],3) for k in ['recall','rounds','pages']],round(s['screen_ms'],3),round(t['screen_ms'],3))
print('SHAPES')
for r in bench:print(r['pages'],round(r['warm_us'],2),round(read(r['pages'],20,3000,256)+r['warm_us'],2))
(P/'SHA256SUMS').write_text('\n'.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name for f in sorted(P.glob('*')) if f.is_file() and f.name!='SHA256SUMS')+'\n')

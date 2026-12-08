"""Native measured baseline plus replacement of resident gather/compute region by finite HBF service.
All output named modeled is a conditional forecast, not physical HBF latency.
"""
import json,statistics,heapq,collections
from pathlib import Path
P=Path(__file__).resolve().parent

def read(pages,lat,bw,qd,banks):
 if not pages:return 0.
 b=[0.]*banks;ev=[];idx=0;link=0.;last=0.
 def admit(t):
  nonlocal idx
  p=pages[idx];bank=p%banks;end=max(t,b[bank])+lat;b[bank]=end;heapq.heappush(ev,(end,0,idx));idx+=1
 for _ in range(min(qd,len(pages))):admit(0)
 while ev:
  t,kind,i=heapq.heappop(ev)
  if kind==0:
   link=max(link,t)+4096/(bw*1000);heapq.heappush(ev,(link,1,i))
  else:
   last=t
   if idx<len(pages):admit(t)
 return last

def pipeline(rr,tile,lat,bw,qd,banks):
 # Global bank/QD/link state persists across tiles. Two tile buffers; issue first two,
 # release a buffer only at that tile's compute completion. No future round lookahead.
 pages=rr['pages'];parts=rr['parts'];chunks=[];pos=0
 for part in parts:chunks.append(pages[pos:pos+part['n']]);pos+=part['n']
 assert pos==len(pages)
 if not tile:
  r=read(pages,lat,bw,qd,banks);g=parts[0]['compute_us'];return r+g,r,g,0.
 from collections import deque
 pending=deque();bank=[0.]*banks;ev=[];active=0;link=0.;returned=[0]*len(parts);nextcompute=0;computing=False;nextissue=0;last=0.
 def addtile():
  nonlocal nextissue
  if nextissue<len(parts):
   for p in chunks[nextissue]:pending.append((nextissue,p))
   nextissue+=1
 def issue(t):
  nonlocal active
  while active<qd and pending:
   c,p=pending.popleft();bb=p%banks;end=max(t,bank[bb])+lat;bank[bb]=end;heapq.heappush(ev,(end,0,c));active+=1
 def compute(t):
  nonlocal computing
  if not computing and nextcompute<len(parts) and returned[nextcompute]==len(chunks[nextcompute]):
   computing=True;heapq.heappush(ev,(t+parts[nextcompute]['compute_us'],2,nextcompute))
 addtile();addtile();issue(0);compute(0)
 while ev:
  t,kind,c=heapq.heappop(ev);last=t
  if kind==0:
   link=max(link,t)+4096/(bw*1000);heapq.heappush(ev,(link,1,c))
  elif kind==1:
   active-=1;returned[c]+=1;compute(t);issue(t)
  else:
   assert c==nextcompute
   computing=False;nextcompute+=1;addtile();issue(t);compute(t)
 assert nextcompute==len(parts) and all(returned[i]==len(chunks[i]) for i in range(len(parts)))
 serial_io=sum(read(c,lat,bw,qd,banks) for c in chunks);comp=sum(p['compute_us'] for p in parts)
 return last,serial_io,comp,serial_io+comp-last

# Accelerated event engine, differential-checked against the independent Python version.
pipeline_reference=pipeline
import ctypes as ct
_lib=ct.CDLL(str(P/'libhbf_model.so'))
_fn=_lib.hbf_span
_fn.argtypes=[ct.POINTER(ct.c_uint32),ct.c_int,ct.POINTER(ct.c_int),ct.POINTER(ct.c_double),ct.c_int,ct.c_int,ct.c_double,ct.c_double,ct.c_int,ct.c_int]
_fn.restype=ct.c_double

def pipeline(rr,tile,lat,bw,qd,banks):
 pages=rr['pages'];parts=rr['parts'];sizes=[p['n'] for p in parts];compute=[p['compute_us'] for p in parts]
 pp=(ct.c_uint32*len(pages))(*pages);ss=(ct.c_int*len(sizes))(*sizes);cc=(ct.c_double*len(compute))(*compute)
 span=_fn(pp,len(pages),ss,cc,len(sizes),2 if tile else 1,lat,bw,qd,banks)
 zz=(ct.c_double*len(compute))(*([0.]*len(compute)))
 serial_io=_fn(pp,len(pages),ss,zz,len(sizes),1,lat,bw,qd,banks)
 assert span>=0 and serial_io>=0
 return span,serial_io,sum(compute),serial_io+sum(compute)-span

def resident_payload_min(rr,tile):
 # Keep graph dispatch/event/advance gaps charged to native overhead. Replace only
 # the earliest feasible resident gather+compute timeline, not the whole span.
 end=[];readend=0.
 for j,p in enumerate(rr['parts']):
  start=max(readend,end[j-2] if j>=2 else 0) if tile else (end[-1] if end else 0)
  readend=start+p['gather_us'];end.append(max(readend,end[-1] if end else 0)+p['compute_us'])
 return end[-1]

def main():
 rows=[]
 for path in [P/'runs.jsonl',P/'wide_related_runs.jsonl']:
  if path.exists():
   with path.open() as f:rows.extend(json.loads(l) for l in f)
 groups=collections.defaultdict(list)
 for r in rows:groups[(r['tile'],r['beam'],r['width'],r['extra'],r['rule'],r['query'])].append(r)
 results=[];audit={'groups':len(groups),'repetitions':len(rows),'same_answers_all_repetitions':True,'unique_pages':True,'same_answers_across_tiles':True}
 for k,rr in groups.items():
  assert sorted(r['rep'] for r in rr)==[0,1,2]
  r=next(x for x in rr if x['rep']==0);assert all(x['ids']==r['ids'] for x in rr)
  pages=[p for z in r['rounds'] for p in z['pages']];assert len(pages)==len(set(pages))==r['pages']
  assert all(0<=p<3333334 for p in pages);assert all(sum(p['n'] for p in z['parts'])==z['n'] for z in r['rounds'])
  w=statistics.mean(x['wall_us'] for x in rr if x['rep']>0)
  span=sum(resident_payload_min(z,k[0]) for z in r['rounds']);meta=sum(z['meta_us'] for z in r['rounds']);extra=w-span
  # Do not silently clip an inconsistent phase subtraction.
  if extra<0:raise ValueError(('negative resident residual',k,w,span))
  for name,lat,bw,qd,banks in [('default',20,3000,256,512),('high_parallel',20,3000,16384,32768),('low_latency',3,3000,16384,32768),('high_latency',50,3000,16384,32768)]:
   pp=[pipeline(z,k[0],lat,bw,qd,banks) for z in r['rounds']]
   results.append(dict(config=list(k[:5]),query=k[5],split='tune' if k[5]<112 else 'validation',scenario=name,recall=r['recall'],resident_ms=w/1000,modeled_ms=(extra+sum(v[0] for v in pp))/1000,read_service_ms=sum(v[1] for v in pp)/1000,compute_ms=sum(v[2] for v in pp)/1000,hidden_ms=sum(v[3] for v in pp)/1000,resident_other_ms=extra/1000,gpu_metadata_ms=meta/1000,rounds=len(r['rounds']),pages=r['pages']))
 # Tile changes only legal batching, not search policy: answers and page sets must match.
 cross=collections.defaultdict(list)
 for k,rr in groups.items():cross[k[1:]].append(next(x for x in rr if x['rep']==0))
 for k,rr in cross.items():
  assert all(x['ids']==rr[0]['ids'] for x in rr)
  ref=[set(z['pages']) for z in rr[0]['rounds']]
  assert all([set(z['pages']) for z in x['rounds']]==ref for x in rr)
 (P/'modeled_per_query.json').write_text(json.dumps(results))
 ag=collections.defaultdict(list)
 for r in results:ag[(tuple(r['config']),r['split'],r['scenario'])].append(r)
 summary=[]
 metrics=['recall','resident_ms','modeled_ms','read_service_ms','compute_ms','hidden_ms','resident_other_ms','gpu_metadata_ms','rounds','pages']
 for (c,split,sc),rr in ag.items():summary.append(dict(config=list(c),split=split,scenario=sc,queries=len(rr),**{f:statistics.mean(x[f] for x in rr) for f in metrics}))
 (P/'summary.json').write_text(json.dumps(summary,indent=2))
 selected=[]
 for sc in ['default','high_parallel','low_latency','high_latency']:
  for target in [.95,.97,.98,.99]:
   for family in ['wide','related','overlap_wide','overlap_related']:
    def family_ok(c):return bool(c[3])==family.endswith('related') and bool(c[0])==family.startswith('overlap')
    tune=[r for r in summary if r['split']=='tune' and r['scenario']==sc and r['recall']>=target and family_ok(r['config'])]
    if not tune:continue
    win=min(tune,key=lambda r:r['modeled_ms']);v=next(r for r in summary if r['config']==win['config'] and r['split']=='validation' and r['scenario']==sc)
    selected.append(dict(target=target,family=family,tune=win,validation=v,validation_meets_target=v['recall']>=target))
 (P/'selected.json').write_text(json.dumps(selected,indent=2));(P/'audit.json').write_text(json.dumps(audit,indent=2));print('DONE',audit)
if __name__=='__main__':main()

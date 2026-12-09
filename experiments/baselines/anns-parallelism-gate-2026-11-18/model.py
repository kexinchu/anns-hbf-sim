import json,heapq,itertools,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'results'
meta=json.loads((OUT/'serial_traces.json').read_text());paths={};structure=[]
if (OUT/'extended_width.json').exists():meta+=json.loads((OUT/'extended_width.json').read_text())['traces']
for m in meta:
 ev=np.fromfile(OUT/f"w{m['beam']}_q{m['qid']}.bin",dtype='u8').reshape(-1,8)
 assert len(ev)==m['stats']['requests']*2
 waves=[];previous=m['begin_ns'];starts=np.unique(ev[ev[:,0]==1,1])
 for start in starts:
  sub=ev[(ev[:,0]==1)&(ev[:,1]==start)];
  # Serial read batches have an equal-size getevents group directly after submission.
  following=ev[(ev[:,0]==2)&(ev[:,1]>=sub[0,2])];end=following[:,2].min();done=following[following[:,2]==end]
  assert len(done)==len(sub)
  assert sorted(sub[:,4].tolist())==sorted(done[:,4].tolist())
  gap=max(0,int(start)-int(previous))/1000;previous=int(end)
  pages=[]
  for e in sub:
   assert int(e[4])%4096==0 and int(e[5])%4096==0
   pages.extend(range(int(e[4])//4096,(int(e[4])+int(e[5]))//4096))
  waves.append((gap,pages))
 tail=max(0,m['end_ns']-previous)/1000;paths[(m['beam'],m['qid'])]=(waves,tail)
 structure.append(dict(beam=m['beam'],qid=m['qid'],rounds=len(waves),pages=sum(len(p) for _,p in waves),mean_wave_pages=float(np.mean([len(p) for _,p in waves])),control_gap_us=sum(g for g,_ in waves)+tail,serial_us=(m['end_ns']-m['begin_ns'])/1000,recall=m['recall']))
def sim(width,concurrency,bw_gbs,lat_us,gaps):
 # Explicit hypothetical device:1024 independent sense engines,16 channels,
 # two page buffers/bank, full4KiB transfer, striped mapping; no host-capacity model.
 bank=[0.]*1024;slots=[[0.,0.] for _ in range(1024)];channels=[0.]*16;flights={}
 rng=np.random.default_rng(811);qids=np.concatenate([rng.permutation(np.arange(200,264)) for _ in range(6)]).tolist()
 pending=iter(range(len(qids)));heap=[];seq=itertools.count();starts={};finishes={};completion=[];transfers=[];physical=0;busy=0.;
 def push(t,q,w):heapq.heappush(heap,(t,next(seq),q,w))
 def admit(t):
  q=next(pending,None)
  if q is not None:
   starts[q]=t;waves,tail=paths[(width,qids[q])];push(t+(waves[0][0] if gaps and waves else 0),q,0)
 for _ in range(min(concurrency,len(qids))):admit(0.)
 while heap:
  t,_,q,w=heapq.heappop(heap);waves,tail=paths[(width,qids[q])]
  if w==len(waves):
   finish=t;finishes[q]=finish;completion.append((finish,q));admit(finish);continue
  gap,pages=waves[w];ready=t;done=ready
  for p in pages:
   if flights.get(p,0)>ready:done=max(done,flights[p]);continue
   b=p%1024;c=b%16;s=0 if slots[b][0]<=slots[b][1] else 1
   sense=max(ready,bank[b],slots[b][s])+lat_us;bank[b]=sense
   transfer=4096/(bw_gbs*1000/16);end=max(sense,channels[c])+transfer
   channels[c]=end;slots[b][s]=end;flights[p]=end;done=max(done,end);physical+=1;busy+=transfer;transfers.append((end-transfer,end))
  following=(waves[w+1][0] if w+1<len(waves) else tail) if gaps else 0
  push(done+following,q,w+1)
 lo=completion[63][0];hi=completion[319][0];duration=np.array([finish-starts[q] for finish,q in completion[64:320]])
 busy_window=sum(max(0,min(b,hi)-max(a,lo)) for a,b in transfers)
 return dict(width=width,concurrency=concurrency,bandwidth_GBs=bw_gbs,sense_us=lat_us,observed_control_gaps=gaps,qps=256e6/(hi-lo),mean_service_us=float(duration.mean()),p95_service_us=float(np.quantile(duration,.95)),link_busy_fraction=busy_window/((hi-lo)*16),physical_reads=physical)
rows=[]
if (OUT/'model.json').exists():rows=json.loads((OUT/'model.json').read_text())['rows']
existing={r['width'] for r in rows}
for w in sorted({m['beam'] for m in meta}-existing):
 for c in [1,4,16,64]:
  for bw in [32,128,512,1536]:
   for lat in [.3,2.73,10.8,40]:
    for gap in [False,True]:rows.append(sim(w,c,bw,lat,gap))
out=dict(scope='hypothetical fixed-wave FCFS resource model, not HBF or SSD prediction; each width has its own freshly generated native search path; NOT optimal scheduling oracle',
 assumptions=dict(banks=1024,channels=16,buffers_per_bank=2,full_page_bytes=4096,mapping='bank=page%1024; channel=bank%16',inflight_coalescing=True,completed_page_cache=False,finite_arrivals=384,measurement='completion64..319 after64warmup; 6 independent permutations of same64 observed queries; empirical repeated mixture, not384unique queries',host_compute_capacity='not modeled; optional observed per-query control gaps only',no_device_calibration=True),structure=structure,rows=rows)
(OUT/'model.json').write_text(json.dumps(out,indent=2));print('MODEL_COMPLETE',len(rows),flush=True)

"""Finite-bank/QD/link cold-read scenario, measured GPU work, bounded two buffers.
Not the calibrated EventLab backend. All times in microseconds.
"""
import json,heapq,statistics,math
from pathlib import Path
from functools import lru_cache
P=Path(__file__).resolve().parent
def read(pages,lat=20.,bw=3000.,qd=256,banks=512):
 if not pages:return 0.
 bank=[0.]*banks;events=[];nxt=0;link=0.;completed=[]
 def admit(t):
  nonlocal nxt
  p=pages[nxt];i=nxt;nxt+=1;b=p%banks
  start=max(t,bank[b]);bank[b]=start+lat
  heapq.heappush(events,(bank[b],0,i))
 for _ in range(min(qd,len(pages))):admit(0.)
 while events:
  t,kind,i=heapq.heappop(events)
  if kind==0:
   link=max(link,t)+4096/(bw*1000)
   heapq.heappush(events,(link,1,i))
  else:
   completed.append(t)
   if nxt<len(pages):admit(t)
 assert len(completed)==len(pages)
 return max(completed)
def checks():
 assert abs(read([0])-(20+4096/3e6))<1e-8
 assert read([0,512])>=40
 assert read([0,1])<21
 assert read([0,1],qd=1)>=40
 assert read([0,1],bw=1)>read([0,1],bw=3000)
 assert read([0,1,2],qd=2)>=40
 return dict(single_page=True,same_bank_serial=True,independent_banks=True,finite_qd=True,serialized_link=True)
def interp(pages,bench,key):
 if pages<=bench[0]['pages']:return bench[0][key]
 for a,b in zip(bench,bench[1:]):
  if a['pages']<=pages<=b['pages']:
   return a[key]+(b[key]-a[key])*(pages-a['pages'])/(b['pages']-a['pages'])
 raise ValueError('unmeasured GPU shape')
def run(row,bench,tile,overlap,lat=20.,bw=3000.,qd=256,kind='graph_us',banks=512):
 total=compute=io=0.;cpu=row['cpu_control_us'];bridge=0.;hidden=0.
 for rr in row['rounds']:
  pages=rr['pages'];chunks=[pages[i:i+tile] for i in range(0,len(pages),tile)]
  readend=0.;compend=[];rds=gps=0.
  for j,chunk in enumerate(chunks):
   r=read(chunk,lat,bw,qd,banks);g=interp(len(chunk),bench,kind)
   # One active read tile and one compute tile, max two resident/inflight tiles.
   start=max(readend,compend[j-2] if j>=2 else 0.) if overlap else (compend[-1] if compend else 0.)
   readend=start+r
   done=max(readend,compend[-1] if compend else 0.)+g
   assert done>=readend and (j<2 or start>=compend[j-2])
   compend.append(done);rds+=r;gps+=g
  total+=compend[-1];compute+=gps;io+=rds;hidden+=rds+gps-compend[-1]
  bridge+=interp(len(chunks[-1]),bench,'bridge_us')
 assert hidden>=-1e-7
 return dict(device_scenario_ms=total/1000,host_controlled_ms=(total+cpu+bridge)/1000,
             compute_ms=compute/1000,read_service_ms=io/1000,overlap_saved_ms=hidden/1000,
             cpu_control_ms=cpu/1000,bridge_ms=bridge/1000)
def aggregate(records):
 return {k:statistics.mean(r[k] for r in records) for k in records[0]}
if __name__=='__main__':
 checks();bench=json.loads((P/'full_compute.json').read_text())
 assert all(b['top256_correct'] for b in bench)
 if any(b['graph_us'] is None for b in bench):
  for b in bench:b['graph_us']=b['event_us']
 rows=[json.loads(l) for l in (P/'traces.jsonl').read_text().splitlines()]
 configs=sorted(set((r['width'],r['extra'],r['rule']) for r in rows))
 assert len(rows)==576
 out=[]
 for config in configs:
  for split in ['tune','validation']:
   rr=[r for r in rows if (r['width'],r['extra'],r['rule'])==config and r['split']==split]
   assert len(rr)==(16 if split=='tune' else 32)
   for r in rr:
    flat=[p for x in r['rounds'] for p in x['pages']]
    assert len(flat)==len(set(flat))==r['page_count']
   for tile in [4,16,64,256,512,1024,2048,4096]:
    for overlap in [False,True]:
     results=[run(r,bench,tile,overlap) for r in rr]
     out.append(dict(config=list(config),split=split,tile=tile,overlap=overlap,
      recall=statistics.mean(r['recall'] for r in rr),pages=statistics.mean(r['page_count'] for r in rr),
      rounds=statistics.mean(len(r['rounds']) for r in rr),**aggregate(results)))
  print('MODELED',config,flush=True)
 (P/'model_summary.json').write_text(json.dumps(out,indent=2))
 # Select baseline and expansion independently on tune only, common recall threshold.
 winners={}
 for family in ['baseline','related']:
  valid=[r for r in out if r['split']=='tune' and r['recall']>=.95 and ((r['config'][1]==0)==(family=='baseline'))]
  if valid:winners[family]=min(valid,key=lambda r:r['host_controlled_ms'])
 sens=[]
 for family,w in winners.items():
  rr=[r for r in rows if list((r['width'],r['extra'],r['rule']))==w['config'] and r['split']=='validation']
  for lat in [3.,20.,50.]:
   for bw in [100.,3000.]:
    for qd in [32,256]:
     for kind in ['graph_us','event_us']:
      vals=[run(r,bench,w['tile'],w['overlap'],lat,bw,qd,kind) for r in rr]
      sens.append(dict(family=family,lat=lat,bw=bw,qd=qd,gpu_kind=kind,**aggregate(vals)))
 result=dict(tune_winners=winners,sensitivity=sens,checks=checks(),hardware_calibrated=False,
  assumptions='4096B cold page,512 banks,p%512 mapping,fixed media service,completion-released QD,serialized payload; no cross-query cache; two tile buffers; round barrier preserved',
  limitations=['Not physical HBF or native CAGRA.','CPU functional traces for 576 runs; 24 sampled GPU closed-loop trajectories independently checked; measured GPU shape interpolation for timing.',
  'host_controlled adds measured Python selection/control and measured D2H bridge; data staging PCIe replaced by HBF scenario.',
  'device_scenario excludes CPU control/bridge: potential target only, not end-to-end.',
  'Static directory construction is offline, capacity approx 640MB IDs+uint16 counts plus mapping; not free raw graph lookahead.',
  'GPU closed-loop validation covers two held-out queries per configuration, not all traces. Centroid metadata adds approximately 2.667GB; directory and mappings approximately 720MB. Selection is Python and unoptimized.'])
 (P/'verdict.json').write_text(json.dumps(result,indent=2))

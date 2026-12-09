"""All numerical analysis and figure generation must run on cloudsys02."""
import socket,json,csv,argparse
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
import numpy as np
P=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--directory',default='integrated_strong');a=ap.parse_args();root=P/a.directory
manifest=json.loads((root/'manifest.json').read_text());assert manifest['complete']
rows=[json.loads((root/n).read_text()) for n in manifest['rows']]
def pipeline(row,bw=3e12,gpu_scale=1.,overlap=True):
 # Explicit legal schedule: all candidate production precedes page processing;
 # unit grouping precedes its first admission. Two slots alternate. GPU-side
 # admissions and consumers serialize. A0,A1,C0,A2,C1,A3,... is the issued order.
 # This is a latency model of this policy, not an overlap oracle or hardware run.
 pr=row['producer'];front=pr['route_ms']+pr['metadata_ms']
 front+=sum(x['prepare_ms']+max(0,x['wall_ms']-x['gpu_ms'])+gpu_scale*x['gpu_ms'] for x in pr['groups'])
 items=[(ui,c) for ui,u in enumerate(row['units']) for c in u['chunks']]
 selection=row['selection']['fused'];tail=gpu_scale*(selection['key_pack_ms']+selection['topk_ms']+row.get('final_pin_release_ms',0.))
 gpu=0.;io=0.;reads={};ends={};grouped=set()
 def admission(k):
  nonlocal gpu,io
  ui,c=items[k];u=row['units'][ui]
  if ui not in grouped:
   gpu+=max(0,u['group_wall_ms']-u['group_ms'])+gpu_scale*u['group_ms'];grouped.add(ui)
  gpu+=gpu_scale*c['admit_ms']
  io=max(io,gpu,ends.get(k-2,0.))+c['cold_pages']*4096/bw*1000
  reads[k]=io
 if not overlap:
  for k,(ui,c) in enumerate(items):
   admission(k);gpu=max(gpu,reads[k])+gpu_scale*(c['fused_ms']+c.get('release_ms',0.));ends[k]=gpu
 else:
  for k in range(min(2,len(items))):admission(k)
  for k,(ui,c) in enumerate(items):
   gpu=max(gpu,reads[k])+gpu_scale*(c['fused_ms']+c.get('release_ms',0.));ends[k]=gpu
   if k+2<len(items):admission(k+2)
 return front+gpu+tail
def producer_overlap(row,bw=3e12):
 # Measured producer groups are nonpreemptive. Consumer work, page metadata,
 # and producer service serialize; only the hypothetical HBF link overlaps.
 p=row['producer'];t=p['route_ms']+p['metadata_ms'];io=t
 items=[(ui,c) for ui,u in enumerate(row['units']) for c in u['chunks']]
 ready=set();grouped=set();pending=[];gi=0;ci=0;consumed=0
 groups=p['groups'];maxslots=0
 while consumed<len(items):
  if ci<len(items) and len(pending)<2:
   ui,c=items[ci];u=row['units'][ui]
   if all(q in ready for q in range(u['start'],u['start']+u['count'])):
    if ui not in grouped:
     t+=u['group_wall_ms'];grouped.add(ui);continue
    t+=c['admit_ms'];io=max(io,t)+c['cold_pages']*4096/bw*1000
    pending.append((ci,io));ci+=1;maxslots=max(maxslots,len(pending));continue
  if pending and pending[0][1]<=t:
   k,end=pending.pop(0);c=items[k][1]
   t+=c['fused_ms']+c.get('release_ms',0.);consumed+=1;continue
  if gi<len(groups):
   g=groups[gi];t+=g['prepare_ms']+g['wall_ms'];ready.update(g['qids']);gi+=1;continue
  assert pending,'dependency deadlock'
  t=max(t,pending[0][1])
 assert maxslots<=2 and gi==len(groups)
 s=row['selection']['fused']
 return t+s['key_pack_ms']+s['topk_ms']+row.get('final_pin_release_ms',0.)
flat=[]
for r in rows:
 p=r['producer'];u=r['units'];c=[x for y in u for x in y['chunks']];pg=p['groups'];sel=r['selection']['fused'];cold=sum(x['cold_pages'] for x in c)
 d=dict(rep=r['rep'],B=r['B'],start=r['start'],mode=r['mode'],route_ms=p['route_ms'],producer_prepare_ms=sum(x['prepare_ms'] for x in pg),producer_gpu_ms=sum(x['gpu_ms'] for x in pg),lut_ms=sum(x['setup_ms'] for x in pg),adc_ms=sum(x['adc_ms'] for x in pg),selection_R_ms=sum(x['cuvs_ms'] for x in pg),tie_and_output_ms=sum(x['stable_ties_ms'] for x in pg),group_ms=sum(x['group_ms'] for x in u),group_wall_ms=sum(x['group_wall_ms'] for x in u),admit_ms=sum(x['admit_ms'] for x in c),gather_ms=sum(x['gather_ms'] for x in c),distance_ms=sum(x['distance_ms'] for x in c),fused_ms=sum(x['fused_ms'] for x in c),release_ms=sum(x.get('release_ms',0.) for x in c),key_pack_ms=sel['key_pack_ms'],topk_ms=sel['topk_ms'],cold_pages=cold,hbf_3TB_ms=cold*4096/3e9,model_serial_ms=pipeline(r,overlap=False),model_two_slot_ms=pipeline(r),model_zero_io_ms=pipeline(r,bw=float('inf')),model_gpu_side_half_ms=pipeline(r,gpu_scale=.5),sampled_device_bytes=r['sampled_device_bytes'],raw_budget_bytes=r['raw_budget_bytes'],offline_reconstruction_ms=sum(x['reconstruction_ms'] for x in u))
 d['final_pin_release_ms']=r.get('final_pin_release_ms',0.)
 d['model_producer_overlap_ms']=producer_overlap(r)
 d['model_producer_overlap_zero_io_ms']=producer_overlap(r,bw=float('inf'))
 assert abs(d['model_producer_overlap_zero_io_ms']-d['model_zero_io_ms'])<.01,'zero-I/O accounting mismatch'
 if r['mode']=='page':assert abs(d['model_producer_overlap_ms']-d['model_two_slot_ms'])<.01,'page barrier scheduling mismatch'
 d['model_producer_overlap_io_gain_pct']=(1-d['model_producer_overlap_zero_io_ms']/d['model_producer_overlap_ms'])*100
 assert d['model_producer_overlap_ms']+1e-5>=d['model_producer_overlap_zero_io_ms']
 d['gpu_side_ms']=d['producer_gpu_ms']+d['group_ms']+d['admit_ms']+d['fused_ms']+d['release_ms']+d['key_pack_ms']+d['topk_ms']+d['final_pin_release_ms']
 d['balance_GBs']=cold*4096/d['gpu_side_ms']/1e6
 d['io_removal_gain_pct']=(1-d['model_zero_io_ms']/d['model_two_slot_ms'])*100
 flat.append(d)
summary=[]
metrics=[k for k in flat[0] if k not in ('rep','B','start','mode')]
for B in [64,128,256,512,1024,2048,4096]:
 for mode in ['query','page']:
  rr=[x for x in flat if x['B']==B and x['mode']==mode];assert rr
  mean={k:float(np.mean([x[k] for x in rr])) for k in metrics}
  summary.append(dict(B=B,mode=mode,samples=len(rr),**mean,model_two_slot_min_ms=min(x['model_two_slot_ms'] for x in rr),model_two_slot_max_ms=max(x['model_two_slot_ms'] for x in rr)))
def csvout(path,rs):
 with path.open('w') as f:w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
csvout(root/'summary.csv',summary);csvout(root/'all_batch_metrics.csv',flat)
sweep=[]
for B in [64,128,256,512,1024,2048,4096]:
 for mode in ['query','page']:
  rr=[x for x in rows if x['B']==B and x['mode']==mode]
  for bw in [50e9,100e9,200e9,500e9,1e12,3e12]:sweep.append(dict(B=B,mode=mode,bandwidth_GBs=bw/1e9,model_ms=float(np.mean([pipeline(x,bw=bw) for x in rr])),producer_overlap_ms=float(np.mean([producer_overlap(x,bw=bw) for x in rr]))))
csvout(root/'bandwidth_sweep.csv',sweep)
scope=['GPU/CPU stage durations are measured on A6000 server with real full1B PQ index and real candidate page addresses. CUDA event spans include host launch gaps; not exclusively SM-active execution.','HBF reads are modeled at3e12 B/s, 4KiB per new cache page. No HBF hardware, bank/sense latency, protocol efficiency or A6000 ingress calibration.','Two-slot schedule serializes GPU-side admission/grouping/consumer work and includes fill/drain. Candidate production is a batch barrier in this implemented policy; no claim of optimal producer/read overlap.','CPU input-image reconstruction, validation, cache perturbation, dataset upload and startup are excluded from HBF serving model; their measured replay overhead is retained separately.','Balance bandwidth is a resource-demand indicator using measured software stage spans, not a calibrated hardware crossover. GPU-side-halving is a hypothetical stage-speedup intervention, not doubling FP32 TFLOPS.','Both query and page modes have actual8GiB raw cache+buffers and measured sampled device usage below32GiB. Sampling does not certify unobserved allocation peaks.']
scope.append('Additional producer-overlap schedule preserves measured producer group order, waits for all queries required by a page unit, serializes GPU-side services, permits at most two pending HBF chunks, and includes fill/drain. This schedule is modeled, not executed on HBF hardware. It does not overlap separate outer batches.')
(root/'analysis.json').write_text(json.dumps(dict(complete=True,summary=summary,scope=scope,model='explicit serial GPU-side service, single ideal HBF link, two buffer slots; barrier and dependency-aware producer overlap'),indent=2))
print(json.dumps([dict(B=x['B'],mode=x['mode'],producer_gpu_ms=x['producer_gpu_ms'],group_ms=x['group_ms'],fused_ms=x['fused_ms'],cold_pages=x['cold_pages'],io_ms=x['hbf_3TB_ms'],model_ms=x['model_two_slot_ms'],io_removal_gain_pct=x['io_removal_gain_pct']) for x in summary]),flush=True)

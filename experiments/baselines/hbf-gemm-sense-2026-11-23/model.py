"""Remote discrete-event replay of the fixed GEMM/whole-list top-k pipeline."""
import socket,ctypes as C,json,csv,multiprocessing as MP,hashlib
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
import numpy as np
P=Path(__file__).resolve().parent
lib=C.CDLL(str(P/'libbank.so'));V=C.c_void_p;I=C.c_int;F=C.c_double
lib.bm_create.argtypes=[I,I,F,F,I];lib.bm_create.restype=V;lib.bm_free.argtypes=[V]
lib.bm_submit.argtypes=[V,V,I,F];lib.bm_submit.restype=I;lib.bm_wait.argtypes=[V,I];lib.bm_wait.restype=F;lib.bm_stats.argtypes=[V,V]
class Bank:
 def __init__(self,b,tr,bw):self.h=lib.bm_create(b,16,tr,bw,2*b//16)
 def submit(self,pp,t):return lib.bm_submit(self.h,pp.ctypes.data,len(pp),t*1000)
 def wait(self,i):return lib.bm_wait(self.h,i)/1000
 def stats(self):x=np.zeros(3,'u8');lib.bm_stats(self.h,x.ctypes.data);return x
 def close(self):lib.bm_free(self.h)
def schedule(bank,chunks,front,work,tail,clock=0.):
 start=clock;t=clock+front;ci=0;pending=[];maxslots=0
 def fill():
  nonlocal ci,maxslots
  while len(pending)<2 and ci<len(chunks):
   g,pp,copy=chunks[ci];pending.append((ci,bank.submit(pp,t)));ci+=1;maxslots=max(maxslots,len(pending))
 fill()
 for group,compute in enumerate(work):
  while pending and chunks[pending[0][0]][0]==group:
   k,h=pending.pop(0);t=max(t,bank.wait(h))+chunks[k][2];fill()
  t+=compute
 assert not pending and ci==len(chunks) and maxslots<=2
 return t+tail,t+tail-start
def service_parts(r,scale=1.):
 st=r['stages_ms'];residual=max(0,r['wall_ms']-sum(st.values()))
 front=st['input_transfer']+st['coarse_route']+st['group_pack_prepare']+residual
 tail=st['global_merge']+st['result_transfer']
 if r['mode']=='mono':work=[st['gemm']+st['local_top10']]
 else:
  work=[x['s1']-x['g0'] for x in r['event_intervals']]
  work[-1]+=st['gemm_selection_span']-sum(work)
 # Counterfactual speeds GEMM/top-k only; route, descriptor, copies, merge unchanged.
 return front,[x*scale for x in work],tail
def mean_row(rr):
 r=json.loads(json.dumps(rr[0]));r['wall_ms']=float(np.mean([x['wall_ms'] for x in rr]))
 r['stages_ms']={k:float(np.mean([x['stages_ms'][k] for x in rr])) for k in r['stages_ms']}
 if r['mode']=='seg':r['event_intervals']=[{k:float(np.mean([x['event_intervals'][i][k] for x in rr])) for k in e} for i,e in enumerate(r['event_intervals'])]
 return r
def worker(config):
 name,b,tr,bw,scale=config
 rows=json.loads((P/'gpu_rows.json').read_text());plans=json.loads((P/'page_trace_summary.json').read_text());adds={(r['B'],r['start']):r for r in json.loads((P/'plan_landing.json').read_text())}
 out=[]
 for B in [64,128,256,512,1024,2048,4096]:
  persistent=Bank(b,tr,bw);persistent_clock=0.
  for plan in [r for r in plans if r['B']==B]:
   start=plan['start'];a=adds[B,start];mono=mean_row([r for r in rows if r['B']==B and r['start']==start and r['mode']=='mono']);seg=mean_row([r for r in rows if r['B']==B and r['start']==start and r['mode']=='seg'])
   mf,mw,mt=service_parts(mono,scale);sf,sw,st=service_parts(seg,scale)
   assert len(sw)==len(plan['groups'])
   cold=[];warm=[]
   for gi,g in enumerate(plan['groups']):
    pp=np.fromfile(P/f'traces/pages_B{B}_{start}_g{gi}.bin',dtype='u4');new=np.fromfile(P/f'traces/new_B{B}_{start}_g{gi}.bin',dtype='u4')
    for c in g['chunks']:cold.append((gi,pp[c['begin']:c['end']],c['copy_ms']))
    for c in a['warm_chunks'][gi]:warm.append((gi,new[c['begin']:c['end']],c['copy_ms']))
   bank=Bank(b,tr,bw);_,io=schedule(bank,[(g,p,0.) for g,p,c in cold],0.,[0.]*len(sw),0.);stats=bank.stats();bank.close()
   assert int(stats[0])==plan['cold_pages']==int(stats[1]+stats[2])
   bank=Bank(b,tr,bw);_,pipeline=schedule(bank,cold,sf+a['cold_plan_ms'],sw,st);bank.close()
   bank=Bank(b,tr,bw);_,mono_endpoint=schedule(bank,[(0,p,c) for g,p,c in cold],mf+a['cold_plan_ms'],[0.],sum(mw)+mt);bank.close()
   copy=sum(c for g,p,c in cold);zero=sf+a['cold_plan_ms']+sum(sw)+st+copy
   assert pipeline+1e-5>=zero
   pfront=sf+a['persistent_plan_ms'];persistent_clock,pwarm=schedule(persistent,warm,pfront,sw,st,persistent_clock)
   # Once every vector is cached, use unchanged monolithic resident endpoint.
   # This is the strongest compatible cache-hit path, not repeated forced eviction.
   warm_hit_baseline=mf+sum(mw)+mt
   if plan['persistent_new_pages']==0 and plan['retained_pages']==1953125:pwarm=warm_hit_baseline
   out.append(dict(scenario=name,B=B,start=start,banks=b,sense_us=tr,link_Bps=bw,compute_scale=scale,cold_pages=plan['cold_pages'],persistent_new_pages=plan['persistent_new_pages'],io_service_ms=io,senses=int(stats[1]),bank_buffer_hits=int(stats[2]),mono_measured_ms=mono['wall_ms'],seg_measured_ms=seg['wall_ms'],cold_plan_ms=a['cold_plan_ms'],landing_copy_ms=copy,gemm_ms=mono['stages_ms']['gemm'],topk_ms=mono['stages_ms']['local_top10'],mono_ingress_model_ms=mono_endpoint,seg_pipeline_model_ms=pipeline,seg_zero_hbf_model_ms=zero,persistent_model_ms=pwarm,fully_cached_measured_ms=mono['wall_ms'],useful_flops=mono['useful_flops']))
  persistent.close();print('MODEL',name,B,flush=True)
 (P/f'model_{name}.json').write_text(json.dumps(out));return out
if __name__=='__main__':
 assert json.loads((P/'gpu_complete.json').read_text())['complete']
 configs=[('link_only',4096,0.,3e12,1.),('primary',512,12.,3e12,1.),('low_parallel',256,20.,3e12,1.),('high_parallel',4096,12.,3e12,1.),('gpu_half',512,12.,3e12,.5),('io_half',512,6.,6e12,1.)]
 (P/'model_protocol.json').write_text(json.dumps(dict(configs=configs,scope='Primary512bank12us retained from previous turn before this GEMM test; otherbank scenarios are boundaries, not calibrated devices. Strict same-bank read-completion ordering, two bank buffers,16channels,2x banks/channel credits. Four fixed compute groups; two256MiB staging slots, measured scatter-to-X copies. GPU group service and copies serialize; HBF transfer may overlap. Batch-cold scenario resets device buffers; persistent scenario uses actual new-page trace and bypasses ingress once full corpus cached. Input-image creation/H2D excluded; ingress interference uncalibrated. GEMM/select binaries unchanged.'),indent=2))
 with MP.Pool(6) as pool:out=sum(pool.map(worker,configs),[])
 with (P/'model_batches.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
 summary=[]
 for name,*_ in configs:
  for B in [64,128,256,512,1024,2048,4096]:
   rr=[x for x in out if x['scenario']==name and x['B']==B]
   summary.append(dict(scenario=name,B=B,**{k:float(np.mean([x[k] for x in rr])) for k in rr[0] if k not in ('scenario','B','start')}))
 (P/'model_summary.json').write_text(json.dumps(summary,indent=2));print('MODEL COMPLETE',flush=True)

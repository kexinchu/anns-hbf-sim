"""Remote-only bank/sense replay; time unit us in C++, ms in output."""
import socket,ctypes as C,json,csv,hashlib,time
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
import numpy as np
P=Path(__file__).resolve().parent
lib=C.CDLL(str(P/'libbank.so'));V=C.c_void_p;I=C.c_int;F=C.c_double
lib.bm_create.argtypes=[I,I,F,F,I];lib.bm_create.restype=V
lib.bm_free.argtypes=[V];lib.bm_submit.argtypes=[V,V,I,F];lib.bm_submit.restype=I
lib.bm_wait.argtypes=[V,I];lib.bm_wait.restype=F;lib.bm_stats.argtypes=[V,V]
class Bank:
 def __init__(self,b=256,tr=20.,channels=16,bw=3e12):self.h=lib.bm_create(b,channels,tr,bw,2*b//channels)
 def submit(self,p,t):p=np.ascontiguousarray(p,dtype='u4');return lib.bm_submit(self.h,p.ctypes.data,len(p),t)
 def wait(self,i):return lib.bm_wait(self.h,i)
 def stats(self):v=np.zeros(3,'u8');lib.bm_stats(self.h,v.ctypes.data);return v
 def close(self):lib.bm_free(self.h)
def selftest():
 # Single bank, two retained page buffers, 4KiB/us link, 20us sense.
 m=Bank(1,20,1,4096e6)
 assert m.wait(m.submit([0],0))==21
 assert m.wait(m.submit([0],21))==22
 assert m.wait(m.submit([1,2],22))==63
 assert m.wait(m.submit([0],63))==84
 assert m.stats().tolist()==[5,4,1];m.close()
 # Two banks sense concurrently, single transfer channel serializes output.
 m=Bank(2,20,1,4096e6);assert m.wait(m.submit([0,1],0))==22;m.close()
 # Double buffering overlaps next sense with transfer, but never overwrites pinned pages.
 m=Bank(1,1,1,4096e6);assert m.wait(m.submit([0,1,2],0))==4;m.close()
 # Zero-sense limit reduces to link bytes even under channel contention.
 m=Bank(2,0,1,4096e6);assert m.wait(m.submit([0,1,2,3],0))==4;m.close()
 return dict(passed=True,cases=4,includes=['buffer hit/miss/eviction','parallel senses and shared channel','double buffer dependency','zero-sense link limit'])
audit=selftest();(P/'model_tests.json').write_text(json.dumps(audit,indent=2))
manifest=json.loads((P/'integrated/manifest.json').read_text());assert manifest['complete']
rows=[json.loads((P/'integrated'/x).read_text()) for x in manifest['rows']]
assert len(rows)==127
output=[]
for banks,tr in [(4096,0.)]+[(b,t) for b in (256,1024,4096) for t in (12.,20.)]:
 for B in (64,128,256,512,1024,2048,4096):
  m=Bank(banks,tr);clock=0.
  for r in sorted([x for x in rows if x['B']==B],key=lambda x:x['start']):
   begin=clock;before=m.stats();p=r['producer'];units=r['units'];assert len(units)==1;u=units[0]
   front=p['route_ms']+p['metadata_ms']+sum(g['prepare_ms']+g['wall_ms'] for g in p['groups'])
   clock+=front*1000+u['group_wall_ms']*1000
   meta=json.loads((P/f"traces/B{B}_{r['start']}.json").read_text());pages=np.fromfile(P/f"traces/B{B}_{r['start']}.bin",dtype='<u4')
   assert len(pages)==meta['npages'] and len(u['chunks'])+1==len(meta['cuts'])
   wait_us=0.;handles={};cold=0;bank_counts=np.zeros(banks,'i8')
   def admit(k):
    global clock,cold
    c=u['chunks'][k];clock+=c['admit_ms']*1000;a,b=meta['cuts'][k:k+2]
    pp=pages[a:b] if c['cold_pages'] else np.empty(0,'u4')
    assert len(pp)==c['cold_pages'];bank_counts[:]+=np.bincount(pp%banks,minlength=banks);cold+=len(pp)
    handles[k]=m.submit(pp,clock)
   for k in range(min(2,len(u['chunks']))):admit(k)
   for k,c in enumerate(u['chunks']):
    ready=m.wait(handles[k]);delay=max(0,ready-clock);wait_us+=delay;clock=max(clock,ready)+c['fused_ms']*1000
    if k+2<len(u['chunks']):admit(k+2)
   s=r['selection']['fused'];clock+=(s['key_pack_ms']+s['topk_ms'])*1000
   after=m.stats();delta=(after-before).tolist();assert delta[0]==cold and delta[1]+delta[2]==cold
   zero=front+u['group_wall_ms']+sum(c['admit_ms']+c['fused_ms'] for c in u['chunks'])+s['key_pack_ms']+s['topk_ms']
   total=(clock-begin)/1000;assert abs(total-zero-wait_us/1000)<1e-5
   output.append(dict(B=B,start=r['start'],banks=banks,sense_us=tr,cold_pages=cold,senses=delta[1],bank_buffer_hits=delta[2],producer_gpu_ms=sum(g['gpu_ms'] for g in p['groups']),group_ms=u['group_ms'],fused_ms=sum(c['fused_ms'] for c in u['chunks']),topk_ms=s['topk_ms'],sense_only_cold_bound_ms=int(bank_counts.max())*tr/1000,link_only_ms=cold*4096/3e9,zero_io_ms=zero,modeled_ms=total,exposed_io_ms=wait_us/1000))
  m.close();print('REPLAY',banks,tr,B,flush=True)
with (P/'batch_model.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(output[0]));w.writeheader();w.writerows(output)
summary=[]
for banks,tr in [(4096,0.)]+[(b,t) for b in (256,1024,4096) for t in (12.,20.)]:
 for B in (64,128,256,512,1024,2048,4096):
  rr=[r for r in output if r['banks']==banks and r['sense_us']==tr and r['B']==B]
  summary.append(dict(B=B,banks=banks,sense_us=tr,**{k:float(np.mean([r[k] for r in rr])) for k in output[0] if k not in ('B','start','banks','sense_us')}))
(P/'summary.json').write_text(json.dumps(summary,indent=2))
with (P/'summary.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
(P/'replay_manifest.json').write_text(json.dumps(dict(complete=True,batches=127,scenarios=7,query_count_per_B=4096,source_sha256={n:hashlib.sha256((P/n).read_bytes()).hexdigest() for n in ['replay.py','bank_model.cpp','run_gpu.py']},scope='Hypothetical parameter sensitivity, not original screenshot reproduction or calibrated hardware. 16 channels share total3TB/s; modulo bank mapping; serial sense per bank; two pinned bank buffers; per-channel credits equal twice its banks; bank buffer state persists across batches; outer GPU cache cold-page trace measured. Batch-level producer barrier and two-host-chunk lookahead retained. No real GPU ingress contention.'),indent=2))

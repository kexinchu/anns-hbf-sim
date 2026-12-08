"""Read-only CPU audit of frozen native BIGANN-1B candidate/page evidence.
Run on kexin-server only. No GPU, new query, training or source mutation.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'
import json, hashlib, importlib.util, time, socket, resource
from pathlib import Path
from collections import OrderedDict
import numpy as np
start=time.monotonic()
resource.setrlimit(resource.RLIMIT_CPU,(300,300))
root=Path('/home/kexin/ivf-shared-layout-2026-11-18')
a=root/'resident6/geometry_native1917_v1/adapter'
f=json.loads((root/'resident6/bank_fit_1917_audit_eval_root_freeze_v1.json').read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
verified={}
for key in ['csr_offsets','csr_ids','csr_pages','csr_masks','query_journal','legacy_model','b_complete','b_audit']:
 p=Path(f['paths'][key]); actual=sha(p); assert actual==f['inputs'][str(p)],key;verified[str(p)]=actual
spec=importlib.util.spec_from_file_location('legacy',f['paths']['legacy_model']); mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
off=np.memmap(a/'query_offsets.u64',dtype=np.uint64,mode='r'); qids=np.memmap(a/'query_ids.u32',dtype=np.uint32,mode='r')
pages=np.memmap(a/'coorder_pages.u64',dtype=np.uint64,mode='r'); masks=np.memmap(a/'coorder_masks.u64',dtype=np.uint64,mode='r')
j=[json.loads(s) for s in (a/'queries.jsonl').read_text().splitlines()]
old=json.loads((root/'resident6/bank_fit_1917_audit_eval_v1/result.json').read_text());oldrows={r['qid']:r for r in old['rows']}
rows=[];qs=[]
for i in range(1917,1981):
 p=np.asarray(pages[int(off[i]):int(off[i+1])]);m=np.asarray(masks[int(off[i]):int(off[i+1])]); r=j[i]
 assert r['qid']==int(qids[i]);assert hashlib.sha256(p.tobytes()).hexdigest()==r['ordered_page_sha256'];assert hashlib.sha256(m.tobytes()).hexdigest()==r['ordered_mask_sha256']
 assert len(set(map(int,p)))==len(p)
 # file bit at 2^38 has no effect on modulo256, but mask explicitly to retain namespace semantics.
 bank=(p & ((1<<38)-1))%256; load=np.bincount(bank.astype(np.int64),minlength=256);cload=np.bincount((bank%16).astype(np.int64),minlength=16)
 req={int(x):int(y).bit_count()*64 for x,y in zip(p,m)};qs.append(req)
 row={'qid':int(qids[i]),'pages':len(p),'sector_bytes':sum(req.values()),'raw_vector_payload_bytes':50000*128,'record_payload_bytes':50000*132,'full_page_bytes':len(p)*4096,'max_bank':int(load.max()),'max_channel':int(cload.max()),'sense_work_balanced_us':len(p)/256*2.72,'sense_work_hottest_us':int(load.max())*2.72,'channel_full_work_us':int(cload.max())*4096/24000,'ideal_256bank_ceil_sense_us':int(np.ceil(len(p)/256))*2.72,'bank_load_cv':float(load.std()/load.mean())}
 for name,kw in [('full',{}),('sectors',{'full':False}),('full_zero_sense',{'tr':0.}),('full_infinite_channel',{'cbw':1e30})]:
  args=dict(banks=256,channels=16,tr=2.72,cbw=24000.,slots=2,full=True,outstanding=32);args.update(kw)
  sim=mod.simulate([req],**args);row[name+'_us']=sim['service_us'];assert sim['senses']==len(p)
 assert abs(row['full_us']-oldrows[row['qid']]['arms']['geometrystripe']['service_us'])<1e-7
 row['resource_lb_us']=max(row['sense_work_hottest_us']+4096/24000,2.72+row['channel_full_work_us'])
 rows.append(row)
 print('query',i-1917+1,file=__import__('sys').stderr,flush=True)
# Ordinary fullpage LRU, original fixed64 order, no claim of production locality.
cache=[]
for mib in [2,8,32]:
 cap=(mib*1024*1024)//(4096+32); lru=OrderedDict(); misses=hits=0
 for req in qs:
  for p in req:
   if p in lru:hits+=1;lru.move_to_end(p)
   else:
    misses+=1;lru[p]=1
    if len(lru)>cap:lru.popitem(last=False)
 cache.append({'budget_mib':mib,'entry_accounting':'4096B payload + assumed32B metadata; policy accounting not measured allocator','capacity_pages':cap,'hits':hits,'misses':misses,'hit_fraction':hits/(hits+misses)})
# Cross-query duplicate-only opportunity. All batch requests are made all-ready, not an online arrival claim.
batches=[]
for b in [1,8,32,64]:
 for s in range(0,64,b):
  chunk=qs[s:s+b]; union=set().union(*(set(x) for x in chunk));total=sum(map(len,chunk))
  ul=np.bincount(np.array([p%256 for p in union]),minlength=256);ucl=np.bincount(np.array([p%16 for p in union]),minlength=16)
  sim=mod.simulate(chunk,banks=256,channels=16,tr=2.72,cbw=24000.,slots=2,full=True,outstanding=32)
  batches.append({'batch':b,'start':s,'page_incidents':total,'union_pages':len(union),'duplicate_fraction':1-len(union)/total,'full_service_us':sim['service_us'],'full_service_perquery_us':sim['service_us']/len(chunk),'sense_hottest_us':int(ul.max())*2.72,'sense_balanced_us':len(union)/256*2.72,'channel_hottest_us':int(ucl.max())*4096/24000,'resource_lb_us':max(int(ul.max())*2.72+4096/24000,2.72+int(ucl.max())*4096/24000)})
batchmeans={str(b):{k:float(np.mean([r[k] for r in batches if r['batch']==b])) for k in batches[0] if k not in ['batch','start']} for b in [1,8,32,64]}
keys=[k for k,v in rows[0].items() if k!='qid']
means={k:float(np.mean([r[k] for r in rows])) for k in keys}
means['remaining_fixed_layout_scheduling_us']=means['full_us']-means['resource_lb_us']
means['fullpage_transfer_amplification_vs_raw_vector']=means['full_page_bytes']/means['raw_vector_payload_bytes']
means['sector_transfer_amplification_vs_raw_vector']=means['sector_bytes']/means['raw_vector_payload_bytes']
means['sense_page_payload_utilization']=means['raw_vector_payload_bytes']/means['full_page_bytes']
means['mean_hottest_over_mean_bank']=float(np.mean([r['sense_work_hottest_us']/r['sense_work_balanced_us'] for r in rows]))
result={'complete':True,'hostname':socket.gethostname(),'scope':'Frozen64 already-exposed development queries, actual native6B/R50k candidate geometry; read-only CPU replay; no GPU/HBF hardware/production arrivals/E2E','model':{'banks':256,'channels':16,'sense_us':2.72,'channel_bytes_us':24000,'page_bytes':4096,'slots':2,'outstanding_per_channel':32,'cache_start':'cold perquery for timing','dependencies':'all final candidate pages ready at t0; no GPU dependency modeled','zero_sense':'counterfactual, not measured achievable hardware','infinite_channel':'counterfactual, not measured achievable hardware'},'hashes_verified':verified,'same_full_model_perquery_parity':True,'means':means,'perquery':rows,'fullpage_lru':cache,'batch_means':batchmeans,'batch_dedup':batches,'wall_seconds':time.monotonic()-start,'maxrss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
print(json.dumps(result,indent=2))

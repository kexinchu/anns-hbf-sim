from pathlib import Path
import json,math,hashlib
import numpy as np
root=Path(__file__).resolve().parent;gt=np.load(root.parent/'shared/exact_l2_ids.npy');rows=[]
for tree in ['endpoints-v2','followup']:
 for d in sorted((root/'formal-evidence'/tree).iterdir()):
  if not d.is_dir() or not (d/'summary.json').exists():continue
  cfg=json.loads((d/'config.json').read_text());summ=json.loads((d/'summary.json').read_text());ans=np.load(d/'answers.npy').reshape(cfg['repeats'],cfg['count'],10);truth=gt[cfg['start']:cfg['start']+cfg['count'],:10]
  assert np.all((ans>=0)&(ans<10004480));assert all(len(set(x))==10 for x in ans.reshape(-1,10));rr=[]
  for k,a in enumerate(ans):
   recall=float(np.mean([len(set(x)&set(g))/10 for x,g in zip(a,truth)]));assert abs(recall-summ['results'][k]['recall_at10'])<1e-12;rr.append(recall)
  assert max(x['memory']['peak'] for x in summ['results'])<=8*1024**3;assert cfg['store']['pinned_bytes']<=1024**3
  tl=[json.loads(s) for s in (d/'timeline.jsonl').read_text().splitlines()];chunks=0;gated=0
  for row in tl:
   assert sum(c['bytes'] for c in row['chunks'])==row['transferred_bytes']==row['miss_pages']*4096
   assert row['request_origin_ns']>=row['pq_end_ns'] and row['completed_ns']<=row['end_ns']
   prev=row['request_origin_ns'];strict_prev=prev;cum=0
   for c in row['chunks']:
    chunks+=1;assert c['bytes']==c['pages']*4096;assert c['host_gather_end_ns']>=c['host_gather_begin_ns'];assert c['copy_submit_ns']>=c['host_gather_end_ns'];cum+=c['bytes']
    if 'virtual_link_begin_ns' in c:
     gated+=1;rate=c['visible_rate_cap_bytes_per_second'];assert c['virtual_link_ready_ns']==c['copy_submit_ns'];assert c['virtual_link_begin_ns']==max(prev,c['copy_submit_ns']);duration=c['virtual_link_end_ns']-c['virtual_link_begin_ns'];assert abs(duration-c['bytes']*1e9/rate)<=1;strict_end=max(strict_prev,c['copy_submit_ns'])+(c['bytes']*1000000000+int(rate)-1)//int(rate);assert c['visible_granted_host_ns']>=strict_end;strict_prev=strict_end;assert c['visible_granted_host_ns']>=c['virtual_link_end_ns'];assert c['gather_enqueued_ns']>=c['visible_granted_host_ns'];assert c['visible_cumulative_bytes']==cum;prev=c['virtual_link_end_ns']
   assert cum==row['transferred_bytes']
  rows.append(dict(case=str(d.relative_to(root)),recalls=rr,all_repeated_answers_identical=bool(all(np.array_equal(ans[0],a) for a in ans[1:])),batch_rows=len(tl),copy_chunks=chunks,gated_chunks=gated,actual_bytes=sum(x['transferred_bytes'] for x in tl),valid_ids_unique_top10=True,strict_resource_cap=True,actual_byte_accounting=True,deadline_and_ready_causality=True,rate_gate_sha256=cfg.get('rate_gate_sha256')))
pairs=[]
f=root/'formal-evidence/followup'
for pq,R,inner in [(128,2048,32),(256,32,128)]:
 x=np.load(f/f'test-pq{pq}-r{R}-stream-i{inner}-cap0/answers.npy');y=np.load(f/f'test-pq{pq}-r{R}-stream-i{inner}-cap1/answers.npy');pairs.append(dict(pq=pq,R=R,unlimited_vs_gated_answers_identical=bool(np.array_equal(x,y))))
report=dict(complete=True,cases=rows,intervention_pairs=pairs,limitations=['Native PQ candidate arrays may have order/boundary nondeterminism; equal output IDs do not assert every candidate request is identical.','Finite3slot ownership is enforced structurally by the common producer/free-queue code; logs do not expose physical HBF credits or bank/sense.','Low128 gated run used finite-slot floor-duration version116f967; later gated runs used ceil versione1f657. All actual grants pass exact rational integer deadlines independently of old rounding.','No GPUbusy-time lower bound is inferred from CUDA API-spanning events.'])
(root/'LOCAL_AUDIT.json').write_text(json.dumps(report,indent=2));print(json.dumps(dict(cases=len(rows),chunks=sum(r['copy_chunks'] for r in rows),gated_chunks=sum(r['gated_chunks'] for r in rows),intervention_pairs=pairs,complete=True)))

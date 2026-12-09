"""Remote CPU summarizer; run only after all timing processes have finished."""
import json,hashlib,socket,statistics
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys01'
r=Path('/dev/shm/hbf-nav-budget2g-kec23008-20261203');sequence=json.loads((r/'trained-test-l4096-sequence-001/complete.json').read_text());rows=[]
for item in sequence:
 path=Path(item['path'])/'summary.json';s=json.loads(path.read_text());assert s['complete'] and s['queries']==[4608,8704] and len(s['records'])==96
 reps=[]
 for rep in range(3):
  rec=[x for x in s['records'] if x['rep']==rep];assert [x['query'] for x in rec]==list(range(4608,8704,128))
  reps.append(dict(rep=rep,recall=s['quality'][rep]['recall'],sum_batch_service_ms=sum(x['service_wall_ns'] for x in rec)/1e6,batch_service_ms=[x['service_wall_ns']/1e6 for x in rec],sum_postservice_audit_ms=sum(x['postservice_audit_wall_ns'] for x in rec)/1e6,requested_vectors=sum(x['traffic']['requested_vector_count'] for x in rec),cache_hit_requests=sum(x['traffic']['cache_hit_requests'] for x in rec),staged_h2d_bytes=sum(x['traffic']['staged_h2d_bytes'] for x in rec),cold_page_deliveries=sum(x['traffic']['cold_page_deliveries'] for x in rec),sum_perbatch_distinct_cold_4k_pages=sum(x['traffic']['distinct_cold_4k_pages'] for x in rec)))
 row=dict(arm=item['arm'],eligible=s['eligible'],reps=reps,median_sum_batch_service_ms=statistics.median(x['sum_batch_service_ms'] for x in reps),memory=s['memory'],summary_path=str(path),summary_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),configuration=s['frozen_configuration'])
 rows.append(row)
result=dict(complete=True,rows=rows,scope='Measured remote A6000 + host/PCIe endpoint; sum_batch_service is the sum of32 separately measured B128 full-production requests, not continuous4096-loop wall or throughput. Excludes post-output auditing/file writing gaps. No HBF hardware latency or sense measurement inferred.',traffic_scope='Raw-vector provider only. Perbatch distinct cold pages summed across batches are not global unique pages. Cold page deliveries are chunkwise deliveries. Graph/PQ mapped requests require separate trace/profile.',model_scope='No modeled HBF E2E produced here.')
(r/'trained-test-l4096-sequence-001/aggregate.json').write_text(json.dumps(result,indent=2));print(json.dumps({x['arm']:dict(recall=[v['recall'] for v in x['reps']],median_sum_batch_service_ms=x['median_sum_batch_service_ms']) for x in rows},indent=2))

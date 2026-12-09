"""Independent bounded trace payload audit. Remote CPU only."""
import hashlib,json,socket
from collections import defaultdict
from pathlib import Path
import numpy as np
assert socket.gethostname()=='kexin-server'
root=Path(__file__).resolve().parent
summary=json.loads((root/'trace8_v1_summary.json').read_text());assert summary['complete']
out=[];reference=None
for tag in ('trace8_v1_trace1_pass0','trace8_v1_trace1_pass1'):
 p=root/tag;j=json.loads((p/'results.json').read_text());rows={x['rid']:x for x in j['rows']};ev=json.loads((p/'io_events.json').read_text());byrid=defaultdict(list);byworker=defaultdict(list)
 for e in ev:
  rr=rows[e['rid']];ts=[e[k] for k in ('enqueue_ns','start_ns','read_begin_ns','read_end_ns','copy_end_ns')]
  assert ts==sorted(ts);assert rr['io_thread_start_ns']<=ts[0]<=ts[-1]<=rr['io_return_ns'];assert e['disk'] in (0,1);assert 0<=e['worker']<16;assert 0<e['requested_pages']<=e['length_pages']<=64
  byrid[e['rid']].append(e);byworker[e['worker']].append(e)
 assert set(byrid)==set(range(8))
 payload={}
 for rid,es in byrid.items():
  rr=rows[rid];assert len(es)==rr['io_stats']['extents']==rr['io_stats']['events_written'];assert sum(e['length_pages']*4096 for e in es)==rr['io_stats']['read_bytes'];assert sum(e['requested_pages'] for e in es)==rr['page_count']
  z=np.load(p/f'request_{rid}_demands.npz');assert z['rid']==rid and z['qid']==rr['qid'];assert len(z['positions'])==rr['candidate_count'];assert len(z['page_keys'])==rr['page_count'];assert hashlib.sha256(z['positions'].tobytes()).hexdigest()==rr['candidate_position_sha256'];assert hashlib.sha256(z['page_keys'].tobytes()).hexdigest()==rr['page_key_sha256']
  payload[rid]={k:hashlib.sha256(z[k].tobytes()).hexdigest() for k in z.files}
 for es in byworker.values():
  es.sort(key=lambda x:x['start_ns']);assert all(x['copy_end_ns']<=y['start_ns'] for x,y in zip(es,es[1:]))
 if reference is None:reference=payload
 assert reference==payload
 def stats(values):return dict(mean=float(np.mean(values)),p99=float(np.quantile(values,.99)),max=float(max(values)))
 out.append(dict(tag=tag,trace_queries=len(byrid),extents=len(ev),payload_identity=True,worker_nonoverlap=True,extent_queue_ms=stats([(e['start_ns']-e['enqueue_ns'])/1e6 for e in ev]),pread_call_ms=stats([(e['read_end_ns']-e['read_begin_ns'])/1e6 for e in ev]),copy_ms=stats([(e['copy_end_ns']-e['read_end_ns'])/1e6 for e in ev])))
q={x['tag']:x for x in summary['results']};pairs=[]
for i in range(2):
 off=q[f'trace8_v1_trace0_pass{i}'];on=q[f'trace8_v1_trace1_pass{i}']
 pairs.append(dict(pass_index=i,off_qps=off['window_qps'],on_qps=on['window_qps'],on_over_off_qps=on['window_qps']/off['window_qps'],off_p99_ms=off['latency_ms']['p99'],on_p99_ms=on['latency_ms']['p99']))
result=dict(complete=True,all_checks_pass=True,rows=out,pairs=pairs,scope='ABBA on/off single pair per order, same 64 query sequence. First 8 query extent and demand payloads only. Faster trace-on measurements do not prove negative overhead; short-run variability precludes a tight perturbation bound. pread API intervals include kernel and device queueing, not NAND-only service.')
(root/'trace8_v1_payload_independent_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

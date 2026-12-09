"""CPU-only review of completed reallocation suites and device-flag overlap."""
import json,socket
from pathlib import Path
assert socket.gethostname()=='kexin-server'
r=Path(__file__).resolve().parent
out={'complete':True,'suites':{}}
for prefix in ('reallocate_screen_v1','reallocate_confirm_v1'):
 suite=json.loads((r/(prefix+'_summary.json')).read_text());assert suite['complete']
 cert=json.loads((r/(prefix+'_independent_audit.json')).read_text());assert cert['all_checks_pass']
 tele=json.loads((r/(prefix+'_devices_independent_audit.json')).read_text());assert tele['complete']
 cases=[];windows=[]
 for c in suite['results']:
  j=json.loads((r/c['tag']/'results.json').read_text());w=j['window'];cfg=c['config'];ledger=c['reallocation_ledger']
  windows.append((c['tag'],w['start_ns'],w.get('drain_end_ns',w['end_ns'])))
  cases.append(dict(tag=c['tag'],depth=cfg['inflight'],cache_mb=cfg['cache_mb'],active=cfg['active'],gap=cfg['gap'],extent=cfg['extent'],qps=c['window_qps'],p99_ms=c['latency_ms']['p99'],read_bytes=c.get('native',{}),recall=c['recall_at10'],ledger=ledger))
 flags=[]
 for x in tele['slow_read_intervals']:
  matches=[dict(tag=t,overlap_seconds=(min(e,x['end_ns'])-max(s,x['start_ns']))/1e9,fully_contained=x['start_ns']>=s and x['end_ns']<=e) for t,s,e in windows if max(s,x['start_ns'])<min(e,x['end_ns'])]
  flags.append(dict(start_ns=x['start_ns'],end_ns=x['end_ns'],overlapping_cases=matches,disks=x['disks']))
 out['suites'][prefix]=dict(cases=cases,device_threshold_flags=flags,scope='Flags are r_await>=5ms; broad merging/deeper queues can have higher await with high throughput. Neither threshold nor temporal overlap establishes a specific device-private cause.')
(r/'REALLOCATION_INDEPENDENT_REVIEW.json').write_text(json.dumps(out,indent=2))
for pre,d in out['suites'].items():
 print(pre)
 for flag in d['device_threshold_flags']:
  print([(x['tag'],round(x['overlap_seconds'],3)) for x in flag['overlapping_cases']],[(k,round(v['read_KiBs']/1024,1),round(v['read_await_ms'] or 0,2)) for k,v in flag['disks'].items()])

"""CPU-only complete selected-load schedule and resource comparison."""
import json,socket
from pathlib import Path
assert socket.gethostname()=='kexin-server'
r=Path(__file__).resolve().parent
load=lambda p:json.loads(p.read_text())
prefixes=('load_shared1_v1','load_optimized1_v1','reallocate_load_v1')
rows=[];schedule0=None;native0=None
for pre in prefixes:
 s=load(r/(pre+'_summary.json'));assert s['complete'];j=load(r/s['results'][0]['tag']/'results.json');m=load(r/s['results'][0]['tag']/'manifest.json');w=j['window'];sc=load(r/s['results'][0]['tag']/'arrival_schedule.json');schedule=[(x['rid'],x['qid'],x['arrival_ns']-w['start_ns']) for x in sc['arrivals']]
 if schedule0 is None:schedule0=schedule
 assert schedule==schedule0
 hashes={Path(k).name:v for k,v in m['source_sha256'].items() if Path(k).suffix in ('.cpp','.hpp') or Path(k).name=='native_service.py'}
 if native0 is None:native0=hashes
 assert hashes==native0,'native harness implementation differs'
 cert=load(r/(pre+'_independent_audit.json'));op=load(r/(pre+'_open_independent_audit.json'));assert cert['all_checks_pass'] and op['complete']
 rows.append(dict(prefix=pre,source_matches=True,same_normalized_schedule=True,config=m['args'],ledger=m.get('reallocation_ledger'),open_statistics=op['rows'][0],read_bytes=j['io']['read_bytes']))
selected=load(r/load(r/'reallocate_load_v1_summary.json')['results'][0]['tag']/'manifest.json')
conf=load(r/'reallocate_confirm_v1_summary.json');matched=next(c for c in conf['results'] if c['config']['inflight']==128);cm=load(r/matched['tag']/'manifest.json')
assert selected['host_slot_bytes']==cm['host_slot_bytes'] and selected['serving_memory']==cm['serving_memory']
for k in ('registered_files','registered_buffers','registered_buffer_bytes','ring_mapping_bytes','ring_mapping_page_bytes','sq_entries','cq_entries','buffer_bytes'):
 assert selected['io_resources'][k]==cm['io_resources'][k]
assert [(x['label'],x['pool_used'],x['pool_reserved']) for x in selected['memory']]==[(x['label'],x['pool_used'],x['pool_reserved']) for x in cm['memory']]
tele=load(r/'reallocate_load_v1_devices_independent_audit.json');flags=[dict(start_offset_s=(x['start_ns']-w['start_ns'])/1e9,end_offset_s=(x['end_ns']-w['start_ns'])/1e9,disks=x['disks']) for x in tele['slow_read_intervals']]
out=dict(complete=True,all_checks_pass=True,rows=rows,selected_host_gpu_payload_matches_confirm=True,selected_device_threshold_flags=flags,scope='Exact arrival/qid schedule and native-harness hashes agree; independent full-drain and per-query checks passed. Different device states, chronology and cache/depth remain. The slow B1 denominator is preserved, not a causal depth speedup. Equal configured 1056MiB cache+read buffers applies only optimized32 versus selected128; not equal all host/kernel memory.')
(r/'SELECTED_OPEN_COMPARISON_INDEPENDENT_AUDIT.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))

"""Read-only independent CPU audit of currently available privileged evidence.
It neither starts tracing nor waits for the collector to finish.
"""
import argparse,datetime,hashlib,json,socket
from pathlib import Path
assert socket.gethostname()=='kexin-server'
ap=argparse.ArgumentParser();ap.add_argument('--directory',required=True);a=ap.parse_args();root=Path(__file__).resolve().parent;p=root/a.directory
raw=(p/'smart.jsonl').read_bytes();lines=raw.splitlines(keepends=True);complete_lines=[];rows=[]
for ln in lines:
 if not ln.endswith(b'\n'):break
 rows.append(json.loads(ln));complete_lines.append(ln)
assert rows
out=root/(a.directory+'_audit_asof_'+str(rows[-1]['monotonic_ns']));out.mkdir(exist_ok=True)
(out/'smart_snapshot.jsonl').write_bytes(b''.join(complete_lines))
for name in ('meta.json','features.json','block.stderr'):
 if (p/name).exists():(out/name).write_bytes((p/name).read_bytes())
fields={'media_errors':(160,16),'error_log_entries':(176,16),'warning_temp_minutes':(192,4),'critical_temp_minutes':(196,4),'thermal_t1_transitions':(216,4),'thermal_t2_transitions':(220,4),'thermal_t1_seconds':(224,4),'thermal_t2_seconds':(228,4)}
health={}
for dev in ('/dev/nvme0','/dev/nvme1'):
 vals=[]
 for x in rows:
  v=x.get(dev,{})
  if 'raw_hex' not in v:continue
  b=bytes.fromhex(v['raw_hex']);assert len(b)==512;assert v['critical_warning']==b[0];assert v['temperature_kelvin']==int.from_bytes(b[1:3],'little')
  for k,(offset,n) in fields.items():assert v[k]==int.from_bytes(b[offset:offset+n],'little')
  vals.append(v)
 health[dev]=dict(valid_samples=len(vals),critical_warning_values=sorted({v['critical_warning'] for v in vals}),temperature_kelvin_range=[min(v['temperature_kelvin'] for v in vals),max(v['temperature_kelvin'] for v in vals)],sensors_kelvin_ranges=[[min(v['sensors_kelvin'][i] for v in vals),max(v['sensors_kelvin'][i] for v in vals)] for i in range(8)],counters={k:dict(first=vals[0][k],last=vals[-1][k],delta=vals[-1][k]-vals[0][k]) for k in fields},max_smart_read_ms=max((v['read_end_ns']-v['read_begin_ns'])/1e6 for v in vals))
intervals=[];tot={}
for old,new in zip(rows,rows[1:]):
 previous={(x['pid'],x['start_ticks']):x for x in old['process_io']};proc=[]
 for x in new['process_io']:
  key=(x['pid'],x['start_ticks']);o=previous.get(key)
  if o is None:continue
  item=dict(pid=x['pid'],start_ticks=x['start_ticks'],comm=x['comm'],read_bytes=x['io']['read_bytes']-o['io']['read_bytes'],write_bytes=x['io']['write_bytes']-o['io']['write_bytes'],cpu_ticks=x['user_ticks']+x['system_ticks']-o['user_ticks']-o['system_ticks']);proc.append(item)
  total=tot.setdefault(key,dict(pid=x['pid'],start_ticks=x['start_ticks'],comm=x['comm'],read_bytes=0,write_bytes=0,cpu_ticks=0))
  for k in ('read_bytes','write_bytes','cpu_ticks'):total[k]+=item[k]
 intervals.append(dict(start_ns=old['monotonic_ns'],end_ns=new['monotonic_ns'],top_read=sorted(proc,key=lambda v:v['read_bytes'],reverse=True)[:10],top_write=sorted(proc,key=lambda v:v['write_bytes'],reverse=True)[:10]))
coverage=[]
for pre in ('load_shared1_v1','load_optimized1_v1','load_optimized2_v1','load_shared2_v1','privileged_repro_v1','privileged_lowload_v1'):
 q=root/(pre+'_summary.json')
 if not q.exists():continue
 s=json.loads(q.read_text())
 if not s['complete']:continue
 tag=s['results'][0]['tag'];w=json.loads((root/tag/'results.json').read_text())['window'];start=w['start_ns'];end=w['drain_end_ns'];overlap=max(0,min(end,rows[-1]['monotonic_ns'])-max(start,rows[0]['monotonic_ns']))/1e9
 matching_processes=[v for v in tot.values() if str(v['pid']) in w['thread_cpu']]
 coverage.append(dict(prefix=pre,overlap_s=overlap,first_smart_relative_s=(rows[0]['monotonic_ns']-start)/1e9,last_smart_relative_s=(rows[-1]['monotonic_ns']-start)/1e9,cohort_elapsed_s=(end-start)/1e9,processes_matching_benchmark_thread_ledger=matching_processes))
result=dict(snapshot_complete=True,collector_complete_not_claimed=True,source_directory=str(p),source_smart_sha256=hashlib.sha256(raw).hexdigest(),saved_complete_lines_sha256=hashlib.sha256(b''.join(complete_lines)).hexdigest(),samples=len(rows),first_utc=datetime.datetime.fromtimestamp(rows[0]['wall_ns']/1e9,datetime.timezone.utc).isoformat(),last_utc=datetime.datetime.fromtimestamp(rows[-1]['wall_ns']/1e9,datetime.timezone.utc).isoformat(),bpf_returncode_values=sorted({v['bpf_returncode'] for v in rows if v['bpf_returncode'] is not None}),health=health,coverage=coverage,top_read_process_deltas=sorted(tot.values(),key=lambda v:v['read_bytes'],reverse=True)[:15],top_write_process_deltas=sorted(tot.values(),key=lambda v:v['write_bytes'],reverse=True)[:15],process_intervals=intervals,scope='Snapshot of a potentially live collector, not final completion. SMART raw fields independently decoded. No BPF data inferred when compilation failed. proc PID io can include waited-child accounting; PID1 jumps are not proof of competing physical IO and totals must not be summed across ancestry. Ten-second sampling misses exited/short-lived processes. Current feature settings do not identify historical autonomous power states. No retrospective exclusion outside SMART coverage.')
(out/'independent_audit.json').write_text(json.dumps(result,indent=2));print(out);print(json.dumps({k:result[k] for k in ('samples','first_utc','last_utc','health','coverage')},indent=2))

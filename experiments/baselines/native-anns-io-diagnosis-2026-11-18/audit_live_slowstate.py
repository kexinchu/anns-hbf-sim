"""CPU-only same-workload alignment of a live slow state; no final-QPS inference."""
import argparse,datetime,json,socket
from pathlib import Path
import numpy as np
assert socket.gethostname()=='kexin-server'
ap=argparse.ArgumentParser();ap.add_argument('--prefix',default='privileged_lowload_v1');ap.add_argument('--directory',default='privileged_20261118T231642Z');a=ap.parse_args();r=Path(__file__).resolve().parent
p=next(r.glob(a.prefix+'_*/arrival_schedule.json'));sc=json.loads(p.read_text());cfg=json.loads((p.parent/'manifest.json').read_text())['args'];first=float(np.random.default_rng(cfg['seed']).exponential(1/cfg['rate']));epoch=sc['arrivals'][0]['arrival_ns']-int(first*1e9);walloff=sc['clock_anchor']['wall_ns']-sc['clock_anchor']['monotonic_ns'];utc=lambda t:datetime.datetime.fromtimestamp((t+walloff)/1e9,datetime.timezone.utc).isoformat()
dp=max(r.glob(a.prefix+'_devices_live_asof_*_independent_audit.json'),key=lambda p:int(p.name.split('_asof_')[1].split('_')[0]));dev=json.loads(dp.read_text());slow=[x for x in dev['slow_read_intervals'] if x['start_ns']>=epoch];assert slow;start=slow[0]['start_ns'];end=slow[-1]['end_ns']
bp=max(r.glob(a.directory+'_bpf_audit_asof_*/independent_audit.json'),key=lambda p:int(p.parent.name.rsplit('_',1)[1]));bpf=json.loads(bp.read_text());bs=[x for x in bpf['intervals'] if x['start_ns']>=epoch and (x['devices_by_first_minor'].get('2',{}).get('driver_mean_ms') or 0)>=5]
sp=max(r.glob(a.directory+'_audit_asof_*/smart_snapshot.jsonl'),key=lambda p:int(p.parent.name.rsplit('_',1)[1]));smart=[json.loads(x) for x in sp.read_text().splitlines()];ss=[x for x in smart if start<=x['monotonic_ns']<=end]
target_pids=[]
for x in smart[-1]['process_io']:
 try:tokens=Path('/proc',str(x['pid']),'cmdline').read_bytes().split(b'\0')
 except OSError:continue
 if a.prefix.encode() in tokens:target_pids.append(x['pid'])
tot={};intervals=0
for old,new in zip(smart,smart[1:]):
 if not (start<=old['monotonic_ns'] and new['monotonic_ns']<=end):continue
 intervals+=1;previous={(x['pid'],x['start_ticks']):x for x in old['process_io']}
 for x in new['process_io']:
  key=(x['pid'],x['start_ticks']);v=previous.get(key)
  if v is None:continue
  o=tot.setdefault(key,dict(pid=x['pid'],comm=x['comm'],read_bytes=0,write_bytes=0,benchmark_live_tag_match=x['pid'] in target_pids))
  for k in ('read_bytes','write_bytes'):o[k]+=x['io'][k]-v['io'][k]
di=[x for x in dev['intervals'] if start<=x['start_ns'] and x['end_ns']<=end];duration=sum(x['duration_s'] for x in di);disk_summary={}
for name in ('nvme0n1','nvme1n1'):
 vals=[(x['disks'][name],x['duration_s']) for x in di];disk_summary[name]=dict(read_MiBs_time_weighted=sum(v['read_KiBs']*dt for v,dt in vals)/duration/1024,write_KiBs_time_weighted=sum(v['write_KiBs']*dt for v,dt in vals)/duration,discard_KiBs_time_weighted=sum(v['discard_KiBs']*dt for v,dt in vals)/duration,read_await_ms_interval_mean=float(np.mean([v['read_await_ms'] for v,dt in vals if v['read_await_ms'] is not None])),aqu_sz_time_weighted=sum(v['aqu_sz']*dt for v,dt in vals)/duration)
health={}
for name in ('/dev/nvme0','/dev/nvme1'):
 vals=[x[name] for x in ss if 'raw_hex' in x[name]];fields=('media_errors','error_log_entries','warning_temp_minutes','critical_temp_minutes','thermal_t1_transitions','thermal_t2_transitions','thermal_t1_seconds','thermal_t2_seconds');health[name]=dict(samples=len(vals),temperature_kelvin=[min(v['temperature_kelvin'] for v in vals),max(v['temperature_kelvin'] for v in vals)],sensor2_kelvin=[min(v['sensors_kelvin'][1] for v in vals),max(v['sensors_kelvin'][1] for v in vals)],critical_warning_values=sorted({v['critical_warning'] for v in vals}),counters_first={k:vals[0][k] for k in fields},counters_delta={k:vals[-1][k]-vals[0][k] for k in fields}) if vals else None
out=dict(snapshot_complete=True,workload_complete_not_claimed=True,prefix=a.prefix,epoch_monotonic_ns=epoch,epoch_utc=utc(epoch),arrival_window_s=cfg['duration'],first_disk_slow_interval_utc=utc(start),last_disk_slow_interval_end_utc=utc(end),disk_slow_offset_s=(start-epoch)/1e9,observed_slow_span_s=(end-start)/1e9,disk_summary=disk_summary,bpf_slow_intervals=bs,smart_during_slow=health,root_process_intervals=intervals,live_tag_matched_pids=target_pids,top_process_read=sorted(tot.values(),key=lambda x:x['read_bytes'],reverse=True)[:15],top_process_write=sorted(tot.values(),key=lambda x:x['write_bytes'],reverse=True)[:15],artifacts=dict(devices=str(dp),bpf=str(bp),smart=str(sp)),scope='Live same-workload evidence only; does not claim final QPS/latency/completion. Device threshold >=5ms is a screen. Clock calibrated BPF issue-completion reflects lower storage stack, not isolated NAND. Raw SMART standard thermal/error counters can remain zero for unreported vendor mechanisms. Process deltas exclude exited/new PIDs and include waited-child accounting; never sum ancestry or call PID1 external IO.')
path=r/(a.prefix+'_live_slowstate_asof_'+str(end)+'.json');path.write_text(json.dumps(out,indent=2));print(path);print(json.dumps({k:v for k,v in out.items() if k not in ('bpf_slow_intervals','top_process_read','top_process_write')},indent=2));print('topread',out['top_process_read'][:6]);print('topwrite',out['top_process_write'][:6])

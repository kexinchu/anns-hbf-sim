"""Same-artifact normal/slow comparison; CPU only, explicit analysis windows."""
import argparse,datetime,json,socket
from pathlib import Path
assert socket.gethostname()=='kexin-server'
ap=argparse.ArgumentParser();ap.add_argument('--prefix',default='privileged_lowload_v1');ap.add_argument('--directory',default='privileged_20261118T231642Z');a=ap.parse_args();r=Path(__file__).resolve().parent
s=json.loads((r/(a.prefix+'_summary.json')).read_text());assert s['complete'];tag=s['results'][0]['tag'];j=json.loads((r/tag/'results.json').read_text());w=j['window'];epoch=w['start_ns'];off=w['measurement_anchor']['wall_ns']-w['measurement_anchor']['monotonic_ns'];utc=lambda t:datetime.datetime.fromtimestamp((t+off)/1e9,datetime.timezone.utc).isoformat()
d=json.loads((r/(a.prefix+'_devices_independent_audit.json')).read_text());assert d['complete'];bp=max(r.glob(a.directory+'_bpf_audit_asof_*/independent_audit.json'),key=lambda p:int(p.parent.name.rsplit('_',1)[1]));b=json.loads(bp.read_text());sp=max(r.glob(a.directory+'_audit_asof_*/smart_snapshot.jsonl'),key=lambda p:int(p.parent.name.rsplit('_',1)[1]));smart=[json.loads(x) for x in sp.read_text().splitlines()];out=[]
for label,lo,hi in (('normal',360,410),('slow',430,790)):
 start=epoch+lo*10**9;end=epoch+hi*10**9;di=[x for x in d['intervals'] if start<=x['start_ns'] and x['end_ns']<=end];bi=[x for x in b['intervals'] if start<=x['start_ns'] and x['end_ns']<=end];ss=[x for x in smart if start<=x['monotonic_ns']<=end];assert di and bi and ss;dt=sum(x['duration_s'] for x in di);ds={}
 for name,minor in (('nvme0n1','0'),('nvme1n1','2')):
  vals=[(x['disks'][name],x['duration_s']) for x in di];bv=[x['devices_by_first_minor'].get(minor,{}) for x in bi];dn=sum(x.get('delta',{}).get('driver_n',0) for x in bv);total=sum(x.get('delta',{}).get('driver_sum_ns',0) for x in bv)
  ds[name]=dict(read_MiBs=sum(v['read_KiBs']*t for v,t in vals)/dt/1024,write_KiBs=sum(v['write_KiBs']*t for v,t in vals)/dt,discard_KiBs=sum(v['discard_KiBs']*t for v,t in vals)/dt,read_await_ms_read_weighted=sum(v['read_await_ms']*v['read_ios'] for v,t in vals if v['read_await_ms'] is not None)/sum(v['read_ios'] for v,t in vals),aqu_sz=sum(v['aqu_sz']*t for v,t in vals)/dt,bpf_driver_read_completions=dn,bpf_driver_mean_ms=total/dn/1e6 if dn else None,bpf_no_insert=sum(x.get('delta',{}).get('no_insert',0) for x in bv),bpf_insert_count=sum(x.get('delta',{}).get('queue_n',0) for x in bv),bpf_overlap=sum(x.get('delta',{}).get('overlap',0) for x in bv),bpf_errors=sum(x.get('delta',{}).get('errors',0) for x in bv),bpf_requeues=sum(x.get('delta',{}).get('requeues',0) for x in bv))
 health={}
 for dev in ('/dev/nvme0','/dev/nvme1'):
  vals=[x[dev] for x in ss];fields=('media_errors','error_log_entries','warning_temp_minutes','critical_temp_minutes','thermal_t1_transitions','thermal_t2_transitions','thermal_t1_seconds','thermal_t2_seconds');health[dev]=dict(samples=len(vals),temperature_kelvin_range=[min(x['temperature_kelvin'] for x in vals),max(x['temperature_kelvin'] for x in vals)],sensor2_kelvin_range=[min(x['sensors_kelvin'][1] for x in vals),max(x['sensors_kelvin'][1] for x in vals)],critical_warning=sorted({x['critical_warning'] for x in vals}),counter_delta={k:vals[-1][k]-vals[0][k] for k in fields})
 proc={}
 for old,new in zip(smart,smart[1:]):
  if not(start<=old['monotonic_ns'] and new['monotonic_ns']<=end):continue
  prev={(x['pid'],x['start_ticks']):x for x in old['process_io']}
  for x in new['process_io']:
   key=(x['pid'],x['start_ticks']);v=prev.get(key)
   if v is None:continue
   q=proc.setdefault(key,dict(pid=x['pid'],comm=x['comm'],benchmark_thread_ledger_match=str(x['pid']) in w['thread_cpu'],read_bytes=0,write_bytes=0))
   for k in ('read_bytes','write_bytes'):q[k]+=x['io'][k]-v['io'][k]
 out.append(dict(state=label,nominal_offset_s=[lo,hi],nominal_utc=[utc(start),utc(end)],diskstats_coverage_s=dt,bpf_coverage_s=sum(x['duration_s'] for x in bi),cpu_busy_pct=sum(x['cpu_busy_pct']*x['duration_s'] for x in di)/dt,cpu_iowait_pct=sum(x['cpu_iowait_pct']*x['duration_s'] for x in di)/dt,completions=sum(start<=x['done_ns']<end for x in j['rows']),disks=ds,smart=health,top_process_read=sorted(proc.values(),key=lambda x:x['read_bytes'],reverse=True)[:8],top_process_write=sorted(proc.values(),key=lambda x:x['write_bytes'],reverse=True)[:8]))
result=dict(complete=True,prefix=a.prefix,source_result=str(r/tag/'results.json'),source_device=str(r/(a.prefix+'_devices_independent_audit.json')),source_bpf=str(bp),source_smart=str(sp),rows=out,scope='Single completed real workload, explicit post-hoc windows: normal360–410s before observed onset, slow430–790s inside the sustained slow state and within root coverage. These are diagnostic windows, not a new controlled benchmark. Whole-contained counter intervals only; layer boundaries differ slightly. CPU busy is machine aggregate. read await weighted by completed reads. SMART counter intervals bounded by observed samples. Parent io counters may include waited children; no ancestry summation. No device-private cause assigned.')
(r/(a.prefix+'_same_run_states_independent_audit.json')).write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

"""Associate completed workload with calibrated, bounded BPF and SMART snapshots."""
import argparse,json,socket
from pathlib import Path
assert socket.gethostname()=='kexin-server'
ap=argparse.ArgumentParser();ap.add_argument('--prefix',required=True);ap.add_argument('--directory',default='privileged_20261118T231642Z');ap.add_argument('--allow-censored-root',action='store_true');a=ap.parse_args();r=Path(__file__).resolve().parent
s=json.loads((r/(a.prefix+'_summary.json')).read_text());assert s['complete']
bp=max(r.glob(a.directory+'_bpf_audit_asof_*/independent_audit.json'),key=lambda p:int(p.parent.name.rsplit('_',1)[1]));b=json.loads(bp.read_text());sp=max(r.glob(a.directory+'_audit_asof_*/independent_audit.json'),key=lambda p:int(p.parent.name.rsplit('_',1)[1]));smart=json.loads(sp.read_text());out=[]
for case in s['results']:
 j=json.loads((r/case['tag']/'results.json').read_text());w=j['window'];start=w['start_ns'];end=w.get('drain_end_ns',w['end_ns']);ints=[x for x in b['intervals'] if start<=x['start_ns'] and x['end_ns']<=end];assert ints;assert b['snapshots'][-1]['monotonic_ns']>=end or a.allow_censored_root,'BPF snapshot does not yet cover full drain';ds={}
 for minor in ('0','2'):
  vals=[x['devices_by_first_minor'].get(minor,{}) for x in ints];keys={k for v in vals for k in v.get('delta',{})};delta={k:sum(v.get('delta',{}).get(k,0) for v in vals) for k in keys};ds[minor]=dict(counters_delta=delta,driver_mean_ms=delta['driver_sum_ns']/delta['driver_n']/1e6 if delta.get('driver_n',0)>0 else None,insert_to_issue_mean_ms=delta.get('queue_sum_ns',0)/delta['queue_n']/1e6 if delta.get('queue_n',0)>0 else None,cumulative_driver_max_ms_at_end=max(v.get('cumulative_driver_max_ms',0) for v in vals))
 rawsmart=[json.loads(x) for x in (sp.parent/'smart_snapshot.jsonl').read_text().splitlines()];ss=[x for x in rawsmart if start<=x['monotonic_ns']<=end];hs={}
 for dev in ('/dev/nvme0','/dev/nvme1'):
  vv=[x[dev] for x in ss if 'raw_hex' in x.get(dev,{})];ks=('media_errors','error_log_entries','warning_temp_minutes','critical_temp_minutes','thermal_t1_transitions','thermal_t2_transitions','thermal_t1_seconds','thermal_t2_seconds');hs[dev]=dict(samples=len(vv),critical_warning_values=sorted({x['critical_warning'] for x in vv}),temperature_kelvin_range=[min(x['temperature_kelvin'] for x in vv),max(x['temperature_kelvin'] for x in vv)],counter_delta={k:vv[-1][k]-vv[0][k] for k in ks}) if vv else None
 proc={}
 for old,new in zip(rawsmart,rawsmart[1:]):
  if not (start<=old['monotonic_ns'] and new['monotonic_ns']<=end):continue
  prev={(x['pid'],x['start_ticks']):x for x in old['process_io']}
  for x in new['process_io']:
   key=(x['pid'],x['start_ticks']);v=prev.get(key)
   if v is None:continue
   o=proc.setdefault(key,dict(pid=x['pid'],comm=x['comm'],read_bytes=0,write_bytes=0,benchmark_thread_ledger_match=str(x['pid']) in w['thread_cpu']))
   for k in ('read_bytes','write_bytes'):o[k]+=x['io'][k]-v['io'][k]
 out.append(dict(tag=case['tag'],window_start_ns=start,drain_end_ns=end,bpf_full_interval_coverage_s=(ints[-1]['end_ns']-ints[0]['start_ns'])/1e9,omitted_start_s=(ints[0]['start_ns']-start)/1e9,omitted_end_s=(end-ints[-1]['end_ns'])/1e9,devices_by_first_minor=ds,smart_in_cohort=hs,top_process_read=sorted(proc.values(),key=lambda v:v['read_bytes'],reverse=True)[:10],top_process_write=sorted(proc.values(),key=lambda v:v['write_bytes'],reverse=True)[:10]))
result=dict(complete=True,prefix=a.prefix,bpf_snapshot=str(bp),smart_snapshot=str(sp),rows=out,scope='Completed workload, bounded available root evidence. BPF cumulative-map differences are approximate full intervals only; edge seconds omitted. Cumulative maximum can include pre-cohort reads. SMART counter deltas use in-cohort samples, leaving edge gaps. Process io uses surviving same-PID/starttime intervals, may include waited-child accounting and omit short-lived processes. No NAND-only or retrospective cause conclusion.')
(r/(a.prefix+'_root_independent_audit.json')).write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

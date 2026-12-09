"""Remote CPU-only cross-layer ten-second timeline; no workload execution."""
import argparse,datetime,json,socket
from pathlib import Path
import numpy as np
assert socket.gethostname()=='kexin-server'
ap=argparse.ArgumentParser();ap.add_argument('--prefix',required=True);a=ap.parse_args();r=Path(__file__).resolve().parent
suite=json.loads((r/(a.prefix+'_summary.json')).read_text());assert suite['complete'];tele=json.loads((r/(a.prefix+'_devices_independent_audit.json')).read_text());assert tele['complete']
out=[]
def avg(v):return float(np.mean(v)) if len(v) else None
for c in suite['results']:
 p=r/c['tag'];j=json.loads((p/'results.json').read_text());w=j['window'];start=w['start_ns'];end=w.get('drain_end_ns',w['end_ns']);z=np.load(p/'native_detail.npz');e=z['events'];anchor=w['measurement_anchor'];wall=(start-anchor['monotonic_ns']+anchor['wall_ns'])/1e9;bins=[]
 for lo in range(0,int((end-start)/1e9)+1,10):
  t0=start+lo*10**9;t1=min(end,t0+10**10);rr=[x for x in j['rows'] if t0<=x['done_ns']<t1];ss=[x for x in tele['intervals'] if x['start_ns']>=t0 and x['end_ns']<=t1]
  b=dict(start_s=lo,end_s=(t1-start)/1e9,completed=len(rr),io_max_ms=max(((x['io_return_ns']-x['io_thread_start_ns'])/1e6 for x in rr),default=None),cpu_busy_mean_pct=avg([x['cpu_busy_pct'] for x in ss]),cpu_iowait_mean_pct=avg([x['cpu_iowait_pct'] for x in ss]),device_samples=len(ss),disks={})
  for disk in (0,1):
   vals=[x['disks'][f'nvme{disk}n1'] for x in ss];sel=(e['disk']==disk)&(e['read_begin_ns']>=t0)&(e['read_begin_ns']<t1);dur=(e['read_end_ns'][sel]-e['read_begin_ns'][sel])/1e6
   b['disks'][str(disk)]=dict(read_MiBs_mean=avg([x['read_KiBs']/1024 for x in vals]),read_await_ms_interval_mean=avg([x['read_await_ms'] for x in vals if x['read_await_ms'] is not None]),aqu_sz_mean=avg([x['aqu_sz'] for x in vals]),profiled_extents=len(dur),profiled_completion_proxy_ms_mean=avg(dur),profiled_completion_proxy_ms_max=float(dur.max()) if len(dur) else None)
  bins.append(b)
 out.append(dict(tag=c['tag'],start_utc=datetime.datetime.fromtimestamp(wall,datetime.timezone.utc).isoformat(),elapsed_s=(end-start)/1e9,process_cpu=w['process_cpu'],bins=bins,slowest_queries=[dict(rid=x['rid'],qid=x['qid'],io_start_s=(x['io_thread_start_ns']-start)/1e9,io_ms=(x['io_return_ns']-x['io_thread_start_ns'])/1e6) for x in sorted(j['rows'],key=lambda x:x['io_return_ns']-x['io_thread_start_ns'],reverse=True)[:10]]))
result=dict(complete=True,cases=out,scope='Only fully contained device intervals in each clipped ten-second bin. Detailed extent population is bounded profiling subset and assigned by read_begin. completion_proxy includes OS/device/scheduler, not NAND-only. Block queue depth may exceed native logical extent cap due to block splitting. No thermal/firmware causal conclusion.')
(r/(a.prefix+'_timeline_independent_audit.json')).write_text(json.dumps(result,indent=2));print('saved',a.prefix,len(out))

"""Remote CPU-only audit of read-only device telemetry, including raw intervals."""
import argparse,json,socket
from pathlib import Path
assert socket.gethostname()=='kexin-server'
ap=argparse.ArgumentParser();ap.add_argument('--prefix',required=True);ap.add_argument('--allow-live',action='store_true');a=ap.parse_args();root=Path(__file__).resolve().parent
raw_lines=(root/(a.prefix+'.devices.jsonl')).read_text().splitlines(keepends=True);lines=[json.loads(x) for x in raw_lines if x.endswith('\n')];assert lines[0]['kind']=='header';finished=lines[-1]['kind']=='footer' and lines[-1]['complete'];assert finished or a.allow_live;ss=[x for x in lines if x['kind']=='sample'];assert not finished or len(ss)==lines[-1]['samples'];assert [x['seq'] for x in ss]==list(range(len(ss)))
def disk(s):return {p[2]:list(map(int,p[3:])) for ln in s['diskstats'].splitlines() if (p:=ln.split())[2] in ('nvme0n1','nvme1n1')}
def cpu(s):return list(map(int,s['cpu_stat'].splitlines()[0].split()[1:9]))
intervals=[];temperatures={};states={};errors=[];durations=[];denials=[]
for s in ss:
 durations.append((s['collection_end_ns']-s['monotonic_ns'])/1e6);denials.append(sum('errno' in p['io'] for p in s['processes']))
 for k,v in s['sysfs'].items():
  if isinstance(v,dict):errors.append(dict(time_ns=s['monotonic_ns'],path=k,error=v));continue
  if '/temp' in k:
   t=s['sysfs_interval_ns'][k];temperatures.setdefault(k,[]).append(dict(start_ns=t[0],end_ns=t[1],value=int(v),duration_ms=(t[1]-t[0])/1e6))
  elif any(n in k for n in ('aer_','runtime_status','runtime_suspended_time','current_link','/state')):states.setdefault(k,set()).add(v)
for p,s in zip(ss,ss[1:]):
 t0=p['diskstats_end_ns'];t1=s['diskstats_end_ns'];dt=(t1-t0)/1e9;assert dt>0
 ds={}
 for name,cur in disk(s).items():
  prev=disk(p)[name];d=[x-y for x,y in zip(cur,prev)];assert all(v>=0 for i,v in enumerate(d) if i!=8)
  ds[name]=dict(read_KiBs=d[2]*.5/dt,read_await_ms=d[3]/d[0] if d[0] else None,read_ios=d[0],write_KiBs=d[6]*.5/dt,discard_KiBs=d[13]*.5/dt if len(d)>13 else 0,aqu_sz=d[10]/(dt*1000),util_pct=d[9]/(dt*10),inflight=cur[8])
 c0=cpu(p);c1=cpu(s);dc=[x-y for x,y in zip(c1,c0)];total=sum(dc);prev={(x['pid'],x['starttime_ticks']):x for x in p['processes']};proc=[]
 for x in s['processes']:
  old=prev.get((x['pid'],x['starttime_ticks']))
  if not old:continue
  cpu_ticks=x['utime_ticks']+x['stime_ticks']-old['utime_ticks']-old['stime_ticks'];v=dict(pid=x['pid'],comm=x['comm'],uid=x['uid'],cpu_cores=cpu_ticks/lines[0]['clock_ticks']/dt)
  if 'read_bytes' in x['io'] and 'read_bytes' in old['io']:
   for k in ('read_bytes','write_bytes','rchar','wchar'):v[k+'_per_s']=(x['io'][k]-old['io'][k])/dt
  proc.append(v)
 intervals.append(dict(start_ns=t0,end_ns=t1,duration_s=dt,disks=ds,cpu_iowait_pct=100*dc[4]/total if total else None,cpu_busy_pct=100*(sum(dc)-dc[3]-dc[4])/total if total else None,top_processes_by_read=sorted(proc,key=lambda v:v.get('read_bytes_per_s',0),reverse=True)[:5],top_processes_by_cpu=sorted(proc,key=lambda v:v['cpu_cores'],reverse=True)[:5]))
slow=[x for x in intervals if (x['disks']['nvme1n1']['read_await_ms'] or 0)>=5 and x['disks']['nvme1n1']['read_ios']>0]
result=dict(complete=True,prefix=a.prefix,samples=len(ss),collector_duration_ms=dict(min=min(durations),mean=sum(durations)/len(durations),max=max(durations)),process_io_denied_range=[min(denials),max(denials)],temperature_summary={k:dict(samples=len(v),min=min(x['value'] for x in v),max=max(x['value'] for x in v),max_read_duration_ms=max(x['duration_ms'] for x in v)) for k,v in temperatures.items()},states={k:sorted(v) for k,v in states.items()},read_errors=errors,slow_read_interval_count=len(slow),slow_read_intervals=slow,temperature_samples=temperatures,intervals=intervals,scope='Counter deltas, exact sample time; r_await>=5ms is a declared screening threshold, not a causal classification. Temperature sample gaps not interpolated. Whole-device counters and permission-limited processes cannot prove exclusive attribution. Monitor itself may perturb device behavior.')
result['complete']=finished;result['live_snapshot']=not finished
filename=a.prefix+'_devices_independent_audit.json' if finished else a.prefix+'_devices_live_asof_'+str(ss[-1]['monotonic_ns'])+'_independent_audit.json'
(root/filename).write_text(json.dumps(result,indent=2))
print(json.dumps({k:v for k,v in result.items() if k not in ('intervals','temperature_samples','slow_read_intervals','states')},indent=2));print('state changes', {k:v for k,v in result['states'].items() if len(v)>1})

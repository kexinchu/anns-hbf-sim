"""CPU-only read parser for root-produced BPF cumulative map snapshots.
Explicitly convert BOOTTIME nsecs to Python CLOCK_MONOTONIC using calibration.
"""
import argparse,hashlib,json,re,socket
from pathlib import Path
assert socket.gethostname()=='kexin-server'
ap=argparse.ArgumentParser();ap.add_argument('--directory',required=True);ap.add_argument('--calibration',default='privileged_v2_clock_calibration.json');a=ap.parse_args();r=Path(__file__).resolve().parent;p=r/a.directory
cal=json.loads((r/a.calibration).read_text());lower=max(x['boottime_ns']-x['monotonic_after_ns'] for x in cal);upper=min(x['boottime_ns']-x['monotonic_before_ns'] for x in cal);assert lower<=upper;offset=(lower+upper)//2
meta=json.loads((p/'meta.json').read_text());raw=(p/'block.log').read_text();stderr=(p/'block.stderr').read_text();assert 'ERROR:' not in stderr;assert 'BPF_ATTACHED_READY' in raw
parts=re.split(r'^MONOTONIC_NS (\d+)\s*$',raw,flags=re.M);snapshots=[]
for i in range(1,len(parts)-2,2):
 boot=int(parts[i]);mono=boot-offset;block=parts[i+1];vals={}
 for name,minor,v in re.findall(r'^@(\w+)\[(\d+)\]: (\d+)\s*$',block,flags=re.M):vals.setdefault(minor,{})[name]=int(v)
 snapshots.append(dict(boottime_ns=boot,monotonic_ns=mono,counters=vals))
assert snapshots
ready=int(re.search(r'BPF_ATTACHED_READY MONOTONIC_NS (\d+)',raw).group(1))-offset
assert -1_000_000_000<ready-meta['start_monotonic_ns']<30_000_000_000,'calibrated readiness inconsistent with collector start'
mapping={Path(k).name:Path(k+'/dev').read_text().strip() for k in ('/sys/class/block/nvme0n1','/sys/class/block/nvme1n1')};intervals=[];nonmonotonic=[]
for old,new in zip(snapshots,snapshots[1:]):
 ds={}
 for minor in set(old['counters'])|set(new['counters']):
  before=old['counters'].get(minor,{});after=new['counters'].get(minor,{});d={k:after.get(k,0)-before.get(k,0) for k in set(before)|set(after) if k!='driver_max_ns'}
  if any(v<0 for v in d.values()):nonmonotonic.append(dict(old=old['monotonic_ns'],new=new['monotonic_ns'],minor=minor,delta=d));continue
  ds[minor]=dict(delta=d,driver_mean_ms=d.get('driver_sum_ns',0)/d['driver_n']/1e6 if d.get('driver_n',0)>0 else None,insert_to_issue_mean_ms=d.get('queue_sum_ns',0)/d['queue_n']/1e6 if d.get('queue_n',0)>0 else None,cumulative_driver_max_ms=after.get('driver_max_ns',0)/1e6)
 intervals.append(dict(start_ns=old['monotonic_ns'],end_ns=new['monotonic_ns'],duration_s=(new['monotonic_ns']-old['monotonic_ns'])/1e9,devices_by_first_minor=ds))
out=r/(a.directory+'_bpf_audit_asof_'+str(snapshots[-1]['monotonic_ns']));out.mkdir(exist_ok=True);(out/'block_snapshot.log').write_text(raw);(out/'clock_calibration.json').write_bytes((r/a.calibration).read_bytes());(out/'block.stderr').write_text(stderr)
result=dict(snapshot_complete=True,collector_complete_not_claimed=True,source=str(p),raw_sha256=hashlib.sha256(raw.encode()).hexdigest(),clock=dict(log_label='MONOTONIC_NS is misleading; observed clock is BOOTTIME',boottime_minus_monotonic_lower_ns=lower,upper_ns=upper,used_offset_ns=offset,uncertainty_width_ns=upper-lower,assumption='No suspend between calibration and these events; independently recheck calibration after run.',ready_monotonic_ns=ready),device_mapping=mapping,snapshots=snapshots,intervals=intervals,nonmonotonic_counter_deltas=nonmonotonic,scope='Live snapshot; last unclosed printed block omitted. Cumulative map prints asynchronous, so differences are approximate intervals, not atomic five-second partitions. driver issue-to-final-completion is below userspace submission but includes OS/driver/controller/media; not NAND-only. queue metric only covers requests with observed insert, no_insert reported separately. Partial completions/requeue attempts/errors preserved. No claims from missing/censored outstanding requests.')
(out/'independent_audit.json').write_text(json.dumps(result,indent=2));print(out);print('offset bounds',lower,upper,'snapshots',len(snapshots),'nonmonotonic',len(nonmonotonic));print('last',snapshots[-1])

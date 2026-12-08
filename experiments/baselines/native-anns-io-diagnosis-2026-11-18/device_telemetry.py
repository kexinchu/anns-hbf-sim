"""Lightweight, read-only 1 s device/process telemetry. No device workloads.

Usage: python3 device_telemetry.py --output PATH.jsonl --seconds 900
Invoke around the workload, then terminate with SIGTERM/SIGINT or duration.
Per-process /proc/PID/io can be permission denied; denial is preserved.
All counter deltas and temperature interpretation belong in a later analysis.
"""
import argparse,glob,json,os,pathlib,signal,socket,time
assert socket.gethostname()=='kexin-server'
ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--seconds',type=float,default=900);ap.add_argument('--interval',type=float,default=1);ap.add_argument('--temperature-interval',type=float,default=5);a=ap.parse_args()
assert a.seconds>0 and a.interval>=0.5 and a.temperature_interval>=1
stop=False
def end(signum,frame):
 global stop
 stop=True
signal.signal(signal.SIGTERM,end);signal.signal(signal.SIGINT,end)
def read(p):
 try:return pathlib.Path(p).read_text().strip()
 except OSError as e:return {'errno':e.errno,'error':str(e)}
paths=[]
for pat in ('/sys/class/nvme/nvme1/hwmon*/temp*_input','/sys/class/nvme/nvme1/hwmon*/temp1_alarm','/sys/class/nvme/nvme*/state','/sys/class/nvme/nvme*/device/current_link*','/sys/class/nvme/nvme*/device/power/runtime_status','/sys/class/nvme/nvme*/device/power/runtime_active_time','/sys/class/nvme/nvme*/device/power/runtime_suspended_time','/sys/class/nvme/nvme*/device/aer_*'):
 paths.extend(p for p in glob.glob(pat) if pathlib.Path(p).is_file())
def process(p):
 raw=read(p/'stat')
 if not isinstance(raw,str):return None
 ix=raw.rfind(')');cols=raw[ix+2:].split()
 if len(cols)<22:return None
 try:uid=p.stat().st_uid
 except OSError:return None
 io=read(p/'io')
 if isinstance(io,str):io={k:int(v) for k,v in (ln.split(':',1) for ln in io.splitlines())}
 return dict(pid=int(p.name),uid=uid,comm=raw[raw.find('(')+1:ix],state=cols[0],ppid=int(cols[1]),utime_ticks=int(cols[11]),stime_ticks=int(cols[12]),starttime_ticks=int(cols[19]),rss_pages=int(cols[21]),io=io)
out=pathlib.Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
with out.open('x',buffering=1) as f:
 def emit(j):f.write(json.dumps(j,separators=(',',':'))+'\n')
 emit(dict(kind='header',host=socket.gethostname(),pid=os.getpid(),wall_ns=time.time_ns(),monotonic_ns=time.monotonic_ns(),clock_ticks=os.sysconf('SC_CLK_TCK'),page_size=os.sysconf('SC_PAGE_SIZE'),interval_s=a.interval,temperature_interval_s=a.temperature_interval,duration_s=a.seconds,scope='Read-only sysfs/proc counters; no GPU/NVMe CLI command or stress; hwmon may issue read-only NVMe admin requests and is not zero perturbation. Only nvme1 temperatures sampled; static thresholds recorded separately. Unsampled temperatures absent, never interpolated. All process io readable under current user, errors retained. Counters cumulative.'))
 start=time.monotonic();deadline=start;nexttemp=start;seq=0
 while not stop and time.monotonic()-start<a.seconds:
  now=time.monotonic()
  if now<deadline:time.sleep(min(deadline-now,0.1));continue
  m0=time.monotonic_ns();wall=time.time_ns()
  disk=read('/proc/diskstats');disk_ns=time.monotonic_ns()
  procs=[x for p in pathlib.Path('/proc').iterdir() if p.name.isdigit() for x in [process(p)] if x is not None]
  sysfs={};sysfs_times={}
  for p in paths:
   if '/hwmon' in p and now<nexttemp:continue
   t=time.monotonic_ns();sysfs[p]=read(p);sysfs_times[p]=[t,time.monotonic_ns()]
  if now>=nexttemp:nexttemp=now+a.temperature_interval
  snap=dict(kind='sample',seq=seq,monotonic_ns=m0,wall_ns=wall,sysfs=sysfs,sysfs_interval_ns=sysfs_times,diskstats=disk,diskstats_end_ns=disk_ns,cpu_stat=read('/proc/stat'),pressure={n:read('/proc/pressure/'+n) for n in ('cpu','io','memory')},meminfo=read('/proc/meminfo'),loadavg=read('/proc/loadavg'),processes=procs,collection_end_ns=time.monotonic_ns())
  emit(snap);seq+=1;deadline+=a.interval
  if deadline<time.monotonic():deadline=time.monotonic()+a.interval
 emit(dict(kind='footer',samples=seq,wall_ns=time.time_ns(),monotonic_ns=time.monotonic_ns(),complete=True,stopped_by_signal=stop))

#!/usr/bin/env python3
"""Run an actual native query command with preserved logs and external telemetry.

No memory-limit enforcement is claimed. GNU time peak RSS and sampled process
tree RSS are complementary measurements. All experiments on the shared NVMe
must acquire the same cooperative flock, including this runner.
"""
import argparse,fcntl,hashlib,json,os,re,socket,subprocess,time
from pathlib import Path

def text(p):
 try:return Path(p).read_text()
 except (OSError,UnicodeError):return None
def telemetry(device):
 disk=[l for l in (text('/proc/diskstats') or '').splitlines() if l.split()[2]==device]
 temps={}
 for p in Path('/sys/class/hwmon').glob('hwmon*'):
  if (text(p/'name') or '').strip()=='nvme':
   temps[str(p)]={q.name:text(q) for q in p.glob('temp*_input')}
 return dict(monotonic_ns=time.monotonic_ns(),wall_time_ns=time.time_ns(),diskstats=disk,loadavg=text('/proc/loadavg'),nvme_temperatures=temps)
def process(pid):
 status=text(f'/proc/{pid}/status')
 if status is None:return None
 vals={}
 for l in status.splitlines():
  if ':' in l:
   k,v=l.split(':',1)
   if k in ['Name','State','VmRSS','VmHWM','VmSwap','Threads']:vals[k]=v.strip()
 vals['io']=text(f'/proc/{pid}/io');vals['pid']=pid
 rollup=text(f'/proc/{pid}/smaps_rollup') or ''
 vals['pss_kib']=next((int(l.split()[1]) for l in rollup.splitlines() if l.startswith('Pss:')),None)
 return vals
def tree(pid):
 seen=set();stack=[pid];out=[]
 while stack:
  p=stack.pop()
  if p in seen:continue
  seen.add(p);r=process(p)
  if r:out.append(r)
  children=text(f'/proc/{p}/task/{p}/children') or ''
  stack.extend(map(int,children.split()))
 return out

ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--lock',type=Path,required=True);ap.add_argument('--device',default='nvme0n1');ap.add_argument('--budget-mib',type=int);ap.add_argument('--timeout',type=int,default=1800);ap.add_argument('command',nargs=argparse.REMAINDER);a=ap.parse_args()
cmd=a.command[1:] if a.command and a.command[0]=='--' else a.command
assert cmd and not a.output.exists();a.output.mkdir(parents=True)
a.lock.parent.mkdir(parents=True,exist_ok=True)
env=dict(os.environ);env['LC_ALL']='C'
manifest=dict(host=socket.gethostname(),command=cmd,cwd=os.getcwd(),budget_mib=a.budget_mib,budget_enforced=False,monitor_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),selected_env={k:env.get(k) for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','LD_LIBRARY_PATH','PIPEANN_SCRATCH_THREADS']})
with a.lock.open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 manifest['before']=telemetry(a.device)
 start=time.monotonic_ns();maxrss=0;timedout=False
 with (a.output/'stdout.log').open('wb') as stdout,(a.output/'stderr.log').open('wb') as stderr,(a.output/'samples.jsonl').open('w') as samples:
  p=subprocess.Popen(['/usr/bin/time','-v','-o',str(a.output/'time.txt'),*cmd],stdout=stdout,stderr=stderr,env=env,start_new_session=True)
  while p.poll() is None:
   rows=tree(p.pid);rss=sum(int(r.get('VmRSS','0 kB').split()[0]) for r in rows);maxrss=max(maxrss,rss)
   samples.write(json.dumps({'monotonic_ns':time.monotonic_ns(),'tree':rows,'sum_rss_kib':rss})+'\n')
   if (time.monotonic_ns()-start)/1e9>a.timeout:
    import signal
    os.killpg(p.pid,signal.SIGTERM);timedout=True
    try:p.wait(timeout=10)
    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
    break
   time.sleep(.05)
  code=p.wait()
 manifest.update(exit_code=code,timed_out=timedout,launch_to_exit_seconds=(time.monotonic_ns()-start)/1e9,after=telemetry(a.device),sampled_tree_peak_rss_kib=maxrss)
 gt=text(a.output/'time.txt') or '';m=re.search(r'Maximum resident set size \(kbytes\):\s*(\d+)',gt)
 peak=int(m.group(1)) if m else None
 manifest.update(gnu_time_peak_rss_kib=peak,measured_budget_pass=(peak is not None and peak<=a.budget_mib*1024) if a.budget_mib else None)
 manifest['scope']='Outer command includes index load and output; native search-only timing must be read separately. Closed-loop search latency is not online queue-inclusive latency. Device counters include other users. Memory cap measured, not enforced.'
 (a.output/'run.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(manifest,indent=2));raise SystemExit(code if code>=0 else 128-code)

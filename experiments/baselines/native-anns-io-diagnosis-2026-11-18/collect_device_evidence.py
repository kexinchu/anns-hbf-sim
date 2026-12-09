"""Read-only machine/log inventory. Run on kexin-server, no device workloads."""
import datetime,json,os,pathlib,socket,subprocess,time
assert socket.gethostname()=='kexin-server'
out=pathlib.Path('/home/kexin/native-anns-io-diagnosis-20261118/device_evidence');out.mkdir(exist_ok=True)
def read(path):
 try:return pathlib.Path(path).read_text()
 except Exception as e:return {'error':str(e)}
inventory={'anchor':{'wall_ns':time.time_ns(),'monotonic_ns':time.monotonic_ns()},'files':{},'commands':{}}
for pattern in ('/sys/class/nvme/nvme*/model','/sys/class/nvme/nvme*/firmware_rev','/sys/class/nvme/nvme*/state','/sys/class/nvme/nvme*/transport','/sys/class/nvme/nvme*/address','/sys/class/nvme/nvme*/hwmon*/temp*','/sys/class/nvme/nvme*/device/current_link*','/sys/class/nvme/nvme*/device/max_link*','/sys/class/nvme/nvme*/device/power/*','/sys/class/nvme/nvme*/device/aer_*','/sys/block/nvme*n1/queue/*','/sys/module/nvme_core/parameters/*','/sys/module/pcie_aspm/parameters/*','/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor','/sys/power/mem_sleep','/proc/sys/kernel/perf_event_paranoid','/proc/sys/kernel/unprivileged_bpf_disabled','/etc/default/smartmontools','/etc/default/thermald'):
 import glob
 for p in glob.glob(pattern):
  if pathlib.Path(p).is_file():inventory['files'][p]=read(p)
cmds=[['date','--iso-8601=ns'],['timedatectl'],['uname','-a'],['uptime'],['lsblk','-o','NAME,MODEL,FSTYPE,SIZE,MOUNTPOINTS'],['findmnt','-T','/home/kexin'],['findmnt','-T','/data'],['lspci','-vv','-s','03:00.0'],['lspci','-vv','-s','00:06.2'],['systemctl','list-timers','--all','--no-pager'],['systemctl','status','thermald','power-profiles-daemon','fstrim.timer','fstrim.service','--no-pager'],['ps','-eo','pid,ppid,user,lstart,etime,pcpu,pmem,comm,args','--sort=-pcpu'],['crontab','-l'],['journalctl','-k','--since','2026-11-18 21:45:00','--until','2026-11-18 22:10:00','--no-pager','-o','short-iso'],['journalctl','--since','2026-11-18 21:45:00','--until','2026-11-18 22:10:00','--no-pager','-o','short-iso']]
for cmd in cmds:
 try:
  c=subprocess.run(cmd,capture_output=True,text=True,timeout=20);inventory['commands'][' '.join(cmd)]={'returncode':c.returncode,'stdout':c.stdout,'stderr':c.stderr}
 except Exception as e:inventory['commands'][' '.join(cmd)]={'error':str(e)}
for p in ('/var/log/kern.log','/var/log/syslog','/etc/crontab','/proc/diskstats','/proc/mounts'):
 v=read(p)
 if isinstance(v,str):(out/(p.strip('/').replace('/','_'))).write_text(v)
 else:inventory['files'][p]=v
for p in pathlib.Path('/etc/cron.d').glob('*'):
 if p.is_file():inventory['files'][str(p)]=read(p)
(out/'inventory.json').write_text(json.dumps(inventory,indent=2))
print('read-only evidence saved',out)

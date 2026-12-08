"""Optional, bounded root-only diagnostic. Reads SMART and attaches block probes.
No writes/reset/format/feature changes; no sysctl changes; no password handling.
Run on kexin-server only. Output remains in this isolated experiment directory.
"""
import argparse,ctypes as C,json,os,pathlib,socket,subprocess,time,signal,hashlib
assert socket.gethostname()=='kexin-server'
P=pathlib.Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--duration',type=int,default=1200);a=ap.parse_args()
assert os.geteuid()==0 and 10<=a.duration<=1800
out=P/('privileged_'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime()));out.mkdir()
class Cmd(C.Structure):
 _fields_=[('opcode',C.c_uint8),('flags',C.c_uint8),('rsvd1',C.c_uint16),('nsid',C.c_uint32),('cdw2',C.c_uint32),('cdw3',C.c_uint32),('metadata',C.c_uint64),('addr',C.c_uint64),('metadata_len',C.c_uint32),('data_len',C.c_uint32)]+[(f'cdw{i}',C.c_uint32) for i in range(10,16)]+[('timeout_ms',C.c_uint32),('result',C.c_uint32)]
assert C.sizeof(Cmd)==72
libc=C.CDLL(None,use_errno=True);ioctl=libc.ioctl
def smart(dev):
 # NVMe Get Log Page, SMART 0x02, RAE=1: preserve async event state.
 fd=os.open(dev,os.O_RDONLY|os.O_CLOEXEC)
 try:
  buf=C.create_string_buffer(512);cmd=Cmd(opcode=2,nsid=0xffffffff,addr=C.addressof(buf),data_len=512,cdw10=(127<<16)|(1<<15)|2,timeout_ms=1000)
  rc=ioctl(fd,C.c_ulong(0xc0484e41),C.byref(cmd))
  if rc<0:raise OSError(C.get_errno(),'Get SMART ioctl failed')
  if rc>0:return dict(nvme_status=rc,error='Get SMART returned NVMe status')
  b=buf.raw;u=lambda x,n:int.from_bytes(b[x:x+n],'little')
  return dict(raw_hex=b.hex(),critical_warning=u(0,1),temperature_kelvin=u(1,2),available_spare=u(3,1),percentage_used=u(5,1),media_errors=u(160,16),error_log_entries=u(176,16),warning_temp_minutes=u(192,4),critical_temp_minutes=u(196,4),sensors_kelvin=[u(200+i*2,2) for i in range(8)],thermal_t1_transitions=u(216,4),thermal_t2_transitions=u(220,4),thermal_t1_seconds=u(224,4),thermal_t2_seconds=u(228,4))
 finally:os.close(fd)
def features(dev):
 # Read current feature settings once. No Set Features command is present.
 fd=os.open(dev,os.O_RDONLY|os.O_CLOEXEC);out={}
 try:
  for fid,n in ((2,0),(12,256)):
   buf=C.create_string_buffer(max(1,n));cmd=Cmd(opcode=10,nsid=0,addr=C.addressof(buf) if n else 0,data_len=n,cdw10=fid,timeout_ms=1000)
   t=time.monotonic_ns();rc=ioctl(fd,C.c_ulong(0xc0484e41),C.byref(cmd))
   out[str(fid)]=dict(rc=rc,errno=C.get_errno() if rc<0 else None,result=cmd.result,data_hex=buf.raw[:n].hex(),read_begin_ns=t,read_end_ns=time.monotonic_ns())
  out['scope']='Get Features current settings: 2 power management, 12 APST. Settings do not establish historical or instantaneous autonomous power state.'
  return out
 finally:os.close(fd)

# Raw tracepoint arg0 is the request pointer on this inspected Linux 6.8 kernel.
# Pair by request identity, count partial completions; do not pair by sector alone.
# Driver issue->complete is a driver/device completion proxy, never NAND service.
bpf=r'''
BEGIN { printf("BPF_ATTACHED_READY MONOTONIC_NS %llu\n",nsecs); }
rawtracepoint:block_rq_insert {
 $r=(struct request*)arg0; $d=$r->q->disk;
 if ((uint64)$d != 0 && $d->major==259 && ($r->cmd_flags&255)==0) { @insert[(uint64)$r]=nsecs; }
}
rawtracepoint:block_rq_issue {
 $r=(struct request*)arg0; $d=$r->q->disk;
 if ((uint64)$d != 0 && $d->major==259 && ($r->cmd_flags&255)==0) {
  $k=(uint64)$r; $m=$d->first_minor;
  if (@issued[$k]) { @overlap[$m]=count(); }
  if (@insert[$k]) { @queue_us[$m]=hist((nsecs-@insert[$k])/1000); @queue_sum_ns[$m]=sum(nsecs-@insert[$k]); @queue_n[$m]=count(); delete(@insert[$k]); }
  else { @no_insert[$m]=count(); }
  @issued[$k]=nsecs; @remaining[$k]=$r->__data_len; @minor[$k]=$m;
 }
}
rawtracepoint:block_rq_complete {
 $k=(uint64)arg0;
 if (@issued[$k]) {
  $m=@minor[$k];
  if (arg1) { @errors[$m]=count(); }
  if (arg2>=@remaining[$k]) {
   $dt=nsecs-@issued[$k]; @driver_us[$m]=hist($dt/1000); @driver_sum_ns[$m]=sum($dt); @driver_n[$m]=count(); @driver_max_ns[$m]=max($dt);
   delete(@issued[$k]); delete(@remaining[$k]); delete(@minor[$k]);
  } else { @remaining[$k]=@remaining[$k]-arg2; @partial[$m]=count(); }
 }
}
rawtracepoint:block_rq_requeue {
 $k=(uint64)arg0;
 if (@issued[$k]) { $m=@minor[$k]; @requeues[$m]=count(); @requeued_attempt_ns[$m]=sum(nsecs-@issued[$k]); delete(@issued[$k]); delete(@remaining[$k]); delete(@minor[$k]); }
}
rawtracepoint:block_rq_merge {
 delete(@insert[(uint64)arg0]);
}
interval:s:5 {
 printf("MONOTONIC_NS %llu\n",nsecs);
 print(@queue_us); print(@queue_sum_ns); print(@queue_n); print(@driver_us); print(@driver_sum_ns); print(@driver_n); print(@driver_max_ns); print(@no_insert); print(@overlap); print(@errors); print(@partial); print(@requeues); print(@requeued_attempt_ns);
}
END { clear(@insert); clear(@issued); clear(@remaining); clear(@minor); }
'''
(out/'block.bt').write_text(bpf)
meta=dict(start_wall_ns=time.time_ns(),start_monotonic_ns=time.monotonic_ns(),duration=a.duration,kernel=os.uname().release,script_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),scope='root-only read diagnostics; BPF request insertion and driver issue/completion, not media timing. Cumulative maps printed every 5s are asynchronous snapshots, not exact 5s partitions. Requeued attempt time counted separately; end-of-run outstanding requests censored. SMART every 10s and current power-feature settings read once, can perturb workload; no system configuration changed')
(out/'meta.json').write_text(json.dumps(meta,indent=2))
log=open(out/'block.log','w');err=open(out/'block.stderr','w')
proc=None;stopping=False
def stop(signum,frame):
 global stopping
 stopping=True
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
end=time.monotonic()+a.duration
try:
 feature_rows={}
 for dev in ('/dev/nvme0','/dev/nvme1'):
  try:feature_rows[dev]=features(dev)
  except Exception as ex:feature_rows[dev]=dict(error=repr(ex))
 (out/'features.json').write_text(json.dumps(feature_rows,indent=2))
 proc=subprocess.Popen(['/usr/bin/bpftrace','-B','line',str(out/'block.bt')],stdout=log,stderr=err,start_new_session=True)
 with open(out/'smart.jsonl','w',buffering=1) as f:
  while time.monotonic()<end and not stopping:
   row=dict(wall_ns=time.time_ns(),monotonic_ns=time.monotonic_ns(),bpf_returncode=proc.poll())
   row['process_io']=[]
   for p in pathlib.Path('/proc').iterdir():
    if not p.name.isdigit():continue
    try:
     stat=(p/'stat').read_text();i=stat.rfind(')');v=stat[i+2:].split()
     counters={k:int(value) for k,value in (s.split(':',1) for s in (p/'io').read_text().splitlines())}
     row['process_io'].append(dict(pid=int(p.name),comm=stat[stat.find('(')+1:i],start_ticks=int(v[19]),user_ticks=int(v[11]),system_ticks=int(v[12]),io=counters))
    except OSError:pass
   for dev in ('/dev/nvme0','/dev/nvme1'):
    begin=time.monotonic_ns()
    try:row[dev]=smart(dev)
    except Exception as ex:row[dev]=dict(error=repr(ex))
    row[dev]['read_begin_ns']=begin;row[dev]['read_end_ns']=time.monotonic_ns()
   f.write(json.dumps(row)+'\n')
   nexttime=min(end,time.monotonic()+10)
   while time.monotonic()<nexttime and not stopping:time.sleep(min(.25,max(0,nexttime-time.monotonic())))
finally:
 if proc is not None and proc.poll() is None:
  os.killpg(proc.pid,signal.SIGINT)
  try:proc.wait(timeout=10)
  except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
 log.close();err.close()
 # Make collected read diagnostics available to the original non-root owner.
 owner=P.stat()
 for p in [out,*out.iterdir()]:os.chown(p,owner.st_uid,owner.st_gid)
 print(out,flush=True)

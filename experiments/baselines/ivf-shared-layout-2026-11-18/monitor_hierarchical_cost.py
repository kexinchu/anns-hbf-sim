import os,json,time
from pathlib import Path
P=Path('/proc/827204');D=Path('/home/kexin/ivf-shared-layout-2026-11-18/resident6/hierarchical');hz=os.sysconf('SC_CLK_TCK');report=dict(pid=827204,scope='Observed current successful-attempt process resource checkpoints; file milestone sampled every0.2s may include up to0.2s of following stage; last sample before exit is lower bound',prior_aborted_preparation_attempts=[dict(pid=824036,observed_elapsed_s_at_least=103,observed_read_bytes_at_least=11858325504,reason='sparse reads before MADV_RANDOM'),dict(pid=824931,observed_elapsed_s_at_least=114,observed_read_bytes_at_least=7622205440,reason='uint32 stored IDs searched with int64 keys induced avoidable conversions'),dict(pid=826410,observed_elapsed_s_at_least=53,observed_read_bytes_at_least=443109376,reason='serial sparse lookup replaced by8I/Oworkers; identical training IDs')],checkpoints=[]);seen=set();lastwrite=0
while P.exists():
 try:
  stat=(P/'stat').read_text().split();io={line.split(':')[0]:int(line.split(':')[1]) for line in (P/'io').read_text().splitlines()};current=dict(elapsed_s=time.clock_gettime(time.CLOCK_BOOTTIME)-int(stat[21])/hz,cpu_user_s=int(stat[13])/hz,cpu_system_s=int(stat[14])/hz,io=io);report['latest']=current
  for name in ('train_parents.npz','training_manifest.json'):
   if name not in seen and (D/name).exists():report['checkpoints'].append(dict(file=name,**current));seen.add(name)
  if time.monotonic()-lastwrite>5:(D/'resource_audit.json').write_text(json.dumps(report,indent=2));lastwrite=time.monotonic()
 except FileNotFoundError:break
 time.sleep(.2)
report['process_exited']=True;(D/'resource_audit.json').write_text(json.dumps(report,indent=2))

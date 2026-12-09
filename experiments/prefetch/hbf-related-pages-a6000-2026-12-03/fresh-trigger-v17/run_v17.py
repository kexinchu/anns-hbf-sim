import subprocess,os,json,shutil,hashlib
from pathlib import Path
p=Path(__file__).resolve().parent;os.chdir(p)
def run(args,log,env=None):
 with open(log,'w') as f:subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=True,env=env)
# Initial DMA diagnostic is complete and audited before installing mapped version.
d=p/'dma-notification-diagnostic';d.mkdir(exist_ok=True)
for pattern in ['smoke*','audit-smoke*','events-smoke*','backend.cu','libbackend.so','build_gpu.log']:
 for f in p.glob(pattern):
  if f.is_file():shutil.move(f,d/f.name)
shutil.copy2('backend-mapped.cu','backend.cu');shutil.copy2('libbackend-mapped.so','libbackend.so')
for B in (1,8):
 name='smoke' if B==1 else 'smoke-b8'
 run(['python3','guard.py','./cosim_hbxim',str(B),'80',str(80+B),'0','7',name],name+'.log')
 run(['python3','audit_search.py',name],'audit-'+name+'.log')
 run(['python3','audit_events.py',name],'events-'+name+'.log')
 print('PASS',name,flush=True)
for name,opts in [('stress-late',{'TEST_PREF_DELAY_PS':'100000000000'}),('stress-frames',{'TEST_FRAMES':'128','TEST_BATCH':'1024'})]:
 run(['python3','guard.py','./cosim_hbxim','1','80','81','6','7',name],name+'.log',dict(os.environ,**opts))
 run(['python3','audit_search.py',name],'audit-'+name+'.log')
 run(['python3','audit_events.py',name],'events-'+name+'.log')
 print('PASS',name,flush=True)
Path('ACCEPTED').touch()
names=[]
for B in (8,1):
 for rep in (0,1):
  name=f'full-b{B}-r{rep}';names.append(name)
  run(['python3','guard.py','./cosim_hbxim',str(B),'144','176','0','7',name],name+'.log',dict(os.environ,FULL_WARM='1',ORDER_SEED=str(rep)))
  print('DONE',name,flush=True)
run(['python3','audit_search.py']+names,'audit-formal.log')
run(['python3','audit_events.py']+names,'events-formal.log')
Path('CHECKED').touch()
print('CHECKED',flush=True)

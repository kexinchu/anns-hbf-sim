from pathlib import Path
import subprocess,os
p=Path(__file__).resolve().parent;os.chdir(p)
def run(args,log,env=None):
 with open(log,'w') as f:subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,env=env,check=True)
def audit(name):
 run(['python3','audit_search.py',name],'audit-'+name+'.log')
 run(['python3','audit_events.py',name],'events-'+name+'.log')
audit('smoke')
run(['python3','guard.py','./cosim_hbxim','8','80','88','0','10','smoke-b8'],'smoke-b8.log');audit('smoke-b8')
for name,B,opts in [('stress-late',1,{'TEST_PREF_DELAY_PS':'100000000000'}),('stress-frames',1,{'TEST_FRAMES':'128'}),('stress-expiry',1,{'TEST_BATCH':'4'}),('stress-b8frames',8,{'TEST_FRAMES':'512'})]:
 run(['python3','guard.py','./cosim_hbxim',str(B),'80',str(80+B),'8','10',name],name+'.log',dict(os.environ,**opts));audit(name)
 print('PASS',name,flush=True)
Path('ACCEPTED').touch()
names=[]
for B in (8,1):
 for rep in (0,1):
  name=f'full-b{B}-r{rep}';names.append(name)
  run(['python3','guard.py','./cosim_hbxim',str(B),'144','176','0','10',name],name+'.log',dict(os.environ,FULL_WARM='1',ORDER_SEED=str(rep)))
  print('DONE',name,flush=True)
run(['python3','audit_search.py']+names,'audit-formal.log')
run(['python3','audit_events.py']+names,'events-formal.log')
Path('CHECKED').touch();print('CHECKED',flush=True)

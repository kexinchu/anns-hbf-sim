import subprocess,os,json
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
def run(args,log,env=None):
 with open(log,'w') as f:subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=True,env=env)
run(['python3','audit_search.py','smoke'],'audit-smoke.log')
run(['python3','audit_events.py','smoke'],'events-smoke.log')
run(['python3','guard.py','./cosim_hbxim','8','80','88','0','5','smoke-b8'],'smoke-b8.log')
run(['python3','audit_search.py','smoke-b8'],'audit-smoke-b8.log')
run(['python3','audit_events.py','smoke-b8'],'events-smoke-b8.log')
Path('ACCEPTED').touch()
names=[]
for B in (8,1):
 for rep in (0,1):
  name=f'full-b{B}-r{rep}';names.append(name)
  run(['python3','guard.py','./cosim_hbxim',str(B),'144','176','0','5',name],name+'.log',dict(os.environ,FULL_WARM='1',ORDER_SEED=str(rep)))
  print('DONE',name,flush=True)
run(['python3','audit_search.py']+names,'audit-formal.log')
run(['python3','audit_events.py']+names,'events-formal.log')
Path('CHECKED').touch()

import json,subprocess,os
from pathlib import Path
p=Path(__file__).resolve().parent;os.chdir(p)
assert (p/'ACCEPTED').exists()
for B in (8,1):
 for rep in (0,1):
  name=f'full-b{B}-r{rep}'
  env=dict(os.environ,FULL_WARM='1',ORDER_SEED=str(rep))
  with open(name+'.log','w') as log:subprocess.run(['python3','guard.py','./cosim_hbxim',str(B),'144','176','0','2',name],stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
  print('DONE',B,rep,flush=True)
Path('RUN_COMPLETE').touch()

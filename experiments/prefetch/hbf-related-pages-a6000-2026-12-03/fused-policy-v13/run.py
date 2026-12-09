import subprocess,json,os
from pathlib import Path
p=Path(__file__).resolve().parent;os.chdir(p)
# Same frozen policies and validation queries; a post-selection implementation
# optimization, NOT a newly independent policy-validation dataset.
for rep in range(2):
 for k in ([0,8] if rep==0 else [8,0]):
  name=f'validation-r{rep}-p{k}'
  with open(name+'.log','w') as log:subprocess.run(['python3','guard.py','./cosim_hbxim','8','144','176',str(k),str(k),name],stdout=log,stderr=subprocess.STDOUT,check=True)
  print('DONE',rep,k,flush=True)
for k in [0,8]:
 name=f'b1-p{k}'
 with open(name+'.log','w') as log:subprocess.run(['python3','guard.py','./cosim_hbxim','1','144','152',str(k),str(k),name],stdout=log,stderr=subprocess.STDOUT,check=True)
Path('RUN_COMPLETE').touch()

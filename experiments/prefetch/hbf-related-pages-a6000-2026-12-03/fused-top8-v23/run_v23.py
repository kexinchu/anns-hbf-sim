from pathlib import Path
import subprocess,os,json
p=Path(__file__).resolve().parent;os.chdir(p)
def run(args,log,env):
 with open(log,'w') as f:subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,env=env,check=True)
def case(name,B,start,end,opts=None):
 env=dict(os.environ,PRESSURE_NORMAL_FIRST='0',TRACE_ALL='1',**(opts or {}));run(['python3','guard.py','./cosim_hbxim',str(B),str(start),str(end),'0','12',name],name+'.log',env)
 run(['python3','audit_search.py',name],'audit-'+name+'.log',env);run(['python3','audit_events.py',name],'events-'+name+'.log',env)
 print('PASS',name,flush=True)
quality=json.load(open('quality-beam256.json'));assert sum(r['recall'] for r in quality[:32])/32>=.95
case('smoke-b1',1,5032,5033);case('smoke-b8',8,5032,5040)
case('stress-late',1,5032,5033,{'TEST_PREF_DELAY_PS':'100000000000'})
case('stress-frames',8,5032,5040,{'TEST_FRAMES':'512'})
case('stress-smallbatch',1,5032,5033,{'TEST_BATCH':'4'})
Path('SMOKE_ACCEPTED').touch()
for B in [8,1]:
 for rep in [0,1]:
  name=f'full-b{B}-r{rep}';env=dict(os.environ,PRESSURE_NORMAL_FIRST='0',TRACE_ALL='1',FULL_WARM='1',ORDER_SEED=str(rep))
  run(['python3','guard.py','./cosim_hbxim',str(B),'5000','5032','0','12',name],name+'.log',env);print('MEASURED',name,flush=True)
# All formal GPU timings precede CPU audits.
for B in [8,1]:
 for rep in [0,1]:
  name=f'full-b{B}-r{rep}';env=dict(os.environ)
  run(['python3','audit_search.py',name],'audit-'+name+'.log',env);run(['python3','audit_events.py',name],'events-'+name+'.log',env);run(['python3','resource_audit.py',str(B),str(rep),'0'],f'resource-b{B}-r{rep}.log',env);print('AUDITED',name,flush=True)
Path('CHECKED').touch();print('ALL_PASS',flush=True)

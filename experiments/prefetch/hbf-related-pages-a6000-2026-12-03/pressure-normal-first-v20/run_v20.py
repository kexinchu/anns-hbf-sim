from pathlib import Path
import subprocess,os,json
p=Path(__file__).resolve().parent;os.chdir(p)
def run(args,log,env=None):
 with open(log,'w') as f:subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,env=env,check=True)
def completed(name,B):
 f=p/(name+'.jsonl');log=p/(name+'.log')
 if not f.exists() or not log.exists():return False
 try:
  rs=[json.loads(l) for l in f.open()]
  return len(rs)==3*B and {r['mode'] for r in rs}=={0,8,10} and log.read_text().count('DONE B=')==3 and 'FAIL ' not in log.read_text()
 except (ValueError,OSError):return False
def audit(name,env):
 run(['python3','audit_search.py',name],'audit-'+name+'.log',env)
 run(['python3','audit_events.py',name],'events-'+name+'.log',env)
for B,rule in [(8,1),(1,0),(1,1),(8,0)]:
 name=f'smoke-b{B}-p{rule}';env=dict(os.environ,PRESSURE_NORMAL_FIRST=str(rule))
 if not completed(name,B):run(['python3','guard.py','./cosim_hbxim',str(B),'80',str(80+B),'0','10',name],name+'.log',env)
 audit(name,env);print('PASS',name,flush=True)
for name,B,opts in [('stress-late',1,{'TEST_PREF_DELAY_PS':'100000000000'}),('stress-frames',1,{'TEST_FRAMES':'128'}),('stress-expiry',1,{'TEST_BATCH':'4'}),('stress-b8frames',8,{'TEST_FRAMES':'512'}),('stress-normal',8,{'TEST_FRAMES':'4096'})]:
 env=dict(os.environ,PRESSURE_NORMAL_FIRST='1',**opts)
 if not completed(name,B):run(['python3','guard.py','./cosim_hbxim',str(B),'80',str(80+B),'0','10',name],name+'.log',env)
 audit(name,env);print('PASS',name,flush=True)
fallback=defer=0
for f in p.glob('stress-*-ledger-*.jsonl'):
 for l in f.open():
  z=json.loads(l)
  if z['event']=='pressure_choice':defer+=z['value']>0 and z['id']>0;fallback+=z['page']==0 and z['id']>0
assert defer and fallback,('unexercised branch',defer,fallback)
(p/'STRESS_BRANCHES.json').write_text(json.dumps(dict(defer_snapshots=defer,fallback_snapshots=fallback)))
Path('ACCEPTED').touch();names=[]
for B in (8,1):
 for rep in (0,1):
  for rule in ((0,1) if rep==0 else (1,0)):
   name=f'full-b{B}-r{rep}-p{rule}';names.append(name)
   env=dict(os.environ,FULL_WARM='1',ORDER_SEED=str(rep),PRESSURE_NORMAL_FIRST=str(rule),TRACE_ALL='1')
   run(['python3','guard.py','./cosim_hbxim',str(B),'144','176','0','10',name],name+'.log',env);print('DONE',name,flush=True)
run(['python3','audit_search.py']+names,'audit-formal.log')
run(['python3','audit_events.py']+names,'events-formal.log')
Path('CHECKED').touch();print('CHECKED',flush=True)

"""Reject corrupted evidence independently of a pre-existing valid verdict."""
import json,pathlib,shutil,subprocess,sys,tempfile
ROOT=pathlib.Path(__file__).resolve().parents[1];source=ROOT/'calibration/haven-page-policy-v1'
cmd=[sys.executable,str(ROOT/'tests/haven_page_policy_build_diff.py'),str(source)]
r=subprocess.run(cmd+[str(source)],capture_output=True,text=True,timeout=60);assert r.returncode==0,r.stderr
with tempfile.TemporaryDirectory() as temporary:
 target=pathlib.Path(temporary)
 for path in source.iterdir():
  if path.is_file():shutil.copy2(path,target/path.name)
 path=sorted(target.glob('*.stderr'))[0];original=path.read_text()
 for key,value in [('sense_ps',1),('ucie_effective_GBps',94),('ucie_grade',True)]:
  d=json.loads(original);d['model'][key]=value;path.write_text(json.dumps(d))
  r=subprocess.run(cmd+[str(target)],capture_output=True,text=True,timeout=60)
  assert r.returncode!=0,key
 path.write_text(original)
 status=sorted(target.glob('*.status.json'))[0];status.write_text('{"exit":1}\n')
 r=subprocess.run(cmd+[str(target)],capture_output=True,text=True,timeout=60);assert r.returncode!=0
 # Common-mode mutations: both builds carry the identical false summary.
 # Byte comparison cannot detect these; only the independent ledger can.
 status_original=json.dumps(dict(exit=0,timed_out=False))
 for fault in ('elapsed','accepted','gate','bool_exit','timed_out','negative_actions','sense_finish','cache_hits','initialization','unknown_summary_field'):
  d=json.loads(original);state=json.loads(status_original)
  if fault=='elapsed':d['elapsed_ps']+=1
  if fault=='accepted':d['actions']['accepted']+=1
  if fault=='gate':d['performance_ready']=True
  if fault=='bool_exit':state['exit']=False
  if fault=='timed_out':state['timed_out']=True
  if fault=='negative_actions':d['actions']['window-release']=-1
  if fault=='sense_finish':d['actions']['sense-finish']=d['actions'].get('sense-finish',0)+1
  if fault=='cache_hits':d['actions']['cache-hit']=d['actions'].get('cache-hit',0)+1
  if fault=='initialization':d['actions']['program-issue']=1
  if fault=='unknown_summary_field':d['hardware_calibrated']=True
  path.write_text(json.dumps(d));status.write_text(json.dumps(state))
  r=subprocess.run(cmd[:2]+[str(target),str(target)],capture_output=True,text=True,timeout=60)
  assert r.returncode!=0,fault
print('PASS: full archived audit and 14 negative evidence checks, including 10 common-mode corruptions')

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
print('PASS: full archived audit and 4 negative evidence checks, including type-sensitive model parameters')

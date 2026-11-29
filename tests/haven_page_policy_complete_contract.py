"""Reject late-tail corruption in full large CHECK evidence, even on both sides."""
import gzip,json,pathlib,shutil,subprocess,sys,tempfile
ROOT=pathlib.Path(__file__).resolve().parents[1]
source=ROOT/'calibration/haven-page-check-complete-v1/original-check'
other=ROOT/'calibration/haven-page-check-v2/merge-check'
cmd=[sys.executable,str(ROOT/'tests/haven_page_policy_build_diff.py')]
r=subprocess.run(cmd+[str(source),str(other)],capture_output=True,text=True,timeout=60);assert r.returncode==0,r.stderr
with tempfile.TemporaryDirectory() as temporary:
 target=pathlib.Path(temporary)
 for p in source.iterdir():
  if p.is_file():shutil.copy2(p,target/p.name)
 for name in ('f32-768-turnover-32-32-64-cold','f32-768-turnover-32-32-64-preread','u8-128-turnover-32-32-64-preread'):
  path=target/(name+'.stdout.gz');original=path.read_bytes();rows=list(map(json.loads,gzip.decompress(original).splitlines()))
  last=next(r for r in reversed(rows) if r['event']=='vector_compute');last['t']+=1
  path.write_bytes(gzip.compress(('\n'.join(map(json.dumps,rows))+'\n').encode(),mtime=0))
  r=subprocess.run(cmd+[str(target),str(target)],capture_output=True,text=True,timeout=60)
  assert r.returncode!=0,name
  path.write_bytes(original)
print('PASS: complete 24-case old/new comparison and 3 independent late-tail rejections')

"""Malformed replay evidence must fail before invoking any runtime."""
import json,pathlib,shutil,subprocess,sys,tempfile
ROOT=pathlib.Path(__file__).resolve().parents[1]
for case,message in [('base','source bytes changed'),('gt','ground truth changed'),('ids','candidate input differs from native search')]:
 with tempfile.TemporaryDirectory() as tmp:
  p=pathlib.Path(tmp);assets=p/'assets';assets.mkdir();candidates=p/'candidates'
  shutil.copytree(ROOT/'calibration/haven-faiss-top100-v1',candidates)
  for name in ['base.u8.gz','queries.u8.gz']:shutil.copyfile(ROOT/'calibration/haven-faiss-frames-v1'/name,assets/name)
  if case=='base':
   path=assets/'base.u8.gz';path.write_bytes(path.read_bytes()+b'x')
  elif case=='gt':
   path=candidates/'ground-truth-top100.json';data=json.loads(path.read_text());data[0][0][0]+=1;path.write_text(json.dumps(data))
  else:
   path=candidates/'top100-candidates-128-pq.json';data=json.loads(path.read_text());data['ids'][0].reverse();path.write_text(json.dumps(data))
  r=subprocess.run([sys.executable,str(ROOT/'tests/haven_faiss_top100_replay.py'),str(p/'must-not-exist'),str(assets),str(candidates),str(p/'out')],capture_output=True,text=True,timeout=20)
  assert r.returncode!=0 and message in r.stderr,r.stderr
  assert json.loads((p/'out/verdict.json').read_text())==dict(valid=False,performance_ready=False)
  assert not list((p/'out').glob('*.stdout'))
print('PASS: altered base, ground truth and native candidate identities rejected before runtime; verdict remains false')

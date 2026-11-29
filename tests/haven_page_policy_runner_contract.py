"""Exercise host-timeout evidence through the real policy test runner."""
import gzip,json,pathlib,subprocess,sys,tempfile
ROOT=pathlib.Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as directory:
 root=pathlib.Path(directory);fake=root/'fake-probe'
 fake.write_text('#!'+sys.executable+'\nimport sys,time\nprint("partial-stdout",flush=True)\nprint("partial-stderr",file=sys.stderr,flush=True)\ntime.sleep(5)\n')
 fake.chmod(0o755)
 output=root/'evidence';output.mkdir();(output/'verdict.json').write_text('{"valid":true}\n')
 cmd=[sys.executable,str(ROOT/'tests/haven_page_policy_contract.py'),str(fake),str(output),'--host-timeout-seconds','1']
 r=subprocess.run(cmd,capture_output=True,text=True,timeout=15)
 assert r.returncode!=0 and 'TimeoutExpired' in r.stderr
 assert json.loads((output/'verdict.json').read_text())==dict(valid=False,performance_ready=False)
 assert json.loads((output/'execution.json').read_text())==dict(host_timeout_seconds=1,full=False,simulated_protocol_changed=False)
 statuses=list(output.glob('*.status.json'));assert len(statuses)==1 and '-default.' in statuses[0].name
 assert json.loads(statuses[0].read_text())==dict(exit=None,timed_out=True)
 stem=statuses[0].name.removesuffix('.status.json')
 assert gzip.decompress((output/(stem+'.stdout.gz')).read_bytes())==b'partial-stdout\n'
 assert (output/(stem+'.stderr')).read_bytes()==b'partial-stderr\n'
 for timeout in ['0','7201','not-an-integer']:
  r=subprocess.run(cmd[:-1]+[timeout],capture_output=True,text=True,timeout=15)
  assert r.returncode!=0
print('PASS: actual subprocess timeout, partial stdout/stderr, stale success reset, invalid host budgets')

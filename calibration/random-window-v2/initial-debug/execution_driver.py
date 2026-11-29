import pathlib,random,subprocess,gzip,json,hashlib,time
root=pathlib.Path('/Users/kexin.chu/Github/paper-manager/Ongoing-Idea/anns-hbf-sim')
out=root/'calibration/random-window-v2'; exe=pathlib.Path('/tmp/haven-check/turnover_probe')
p=json.loads((out/'protocol.json').read_text()); order=list(range(p['pages']));random.Random(p['seed']).shuffle(order)
raw=''.join(f'{i*4096}\n' for i in order*p['rounds']+order[:p['tail_guard_requests']]).encode()
(out/'input.gz').write_bytes(gzip.compress(raw,mtime=0))
(out/'binary.json').write_text(json.dumps({'sha256':hashlib.sha256(exe.read_bytes()).hexdigest(),'path':str(exe)},indent=2))
for mode in p['modes']:
 for size in p['request_bytes']:
  stem=f'{mode}-{size}';t=time.monotonic()
  r=subprocess.run([str(exe),str(size),str(p['qd']),str(p['pages']),mode],input=raw,capture_output=True,timeout=600)
  (out/(stem+'.jsonl.gz')).write_bytes(gzip.compress(r.stdout,mtime=0))
  (out/(stem+'.stderr')).write_bytes(r.stderr)
  status={'exit':r.returncode,'wall_seconds':time.monotonic()-t}
  (out/(stem+'.status.json')).write_text(json.dumps(status));print(stem,status,flush=True)
  assert r.returncode==0

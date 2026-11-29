import gzip,hashlib,json,os,pathlib,subprocess,time,sys
root=pathlib.Path(__file__).resolve().parents[2];out=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(root/'scripts'))
from response_queue_reference import predict
exe=pathlib.Path('/tmp/turnover-stage-indexed')
raw=b'\n'.join(gzip.decompress((root/'calibration/random-window-v2/input.gz').read_bytes()).splitlines()[:2048])+b'\n'
p={'requests':2048,'qd':128,'bytes':4096,'initialized_pages':3072,'modes':['service-v2','payload-v3'],
 'input_sha256':hashlib.sha256(raw).hexdigest(),'binary_sha256':hashlib.sha256(exe.read_bytes()).hexdigest(),
 'cpu_timeout_seconds':300,'fit_data':[],'performance_ready':False,'full_long_run':False}
assert not (out/'protocol.json').exists(),'no overwrite'
(out/'protocol.json').write_text(json.dumps(p,indent=2)+'\n')
(out/'input.gz').write_bytes(gzip.compress(raw,mtime=0))
(out/'verdict.json').write_text('{"valid":false,"performance_ready":false}\n')
results=[]
for mode in p['modes']:
 path=out/(mode+'.events.jsonl');env=dict(os.environ);env.pop('PROFILE',None);env['TURNOVER_EVENTS']=str(path)
 t=time.monotonic()
 try:r=subprocess.run([str(exe),'4096','128','3072',mode],input=raw,capture_output=True,env=env,timeout=300)
 except subprocess.TimeoutExpired as e:
  (out/(mode+'.status.json')).write_text(json.dumps({'exit':None,'timed_out':True}));raise
 (out/(mode+'.status.json')).write_text(json.dumps({'exit':r.returncode,'wall_seconds':time.monotonic()-t}))
 (out/(mode+'.stdout.gz')).write_bytes(gzip.compress(r.stdout,mtime=0));(out/(mode+'.stderr.txt')).write_bytes(r.stderr)
 assert r.returncode==0,r.stderr
 stem=root/f'calibration/check-scan-v1/{mode}-4096-after'
 assert r.stdout==gzip.decompress(pathlib.Path(str(stem)+'.jsonl.gz').read_bytes())
 assert r.stderr==pathlib.Path(str(stem)+'.stderr').read_bytes()
 rows=[json.loads(l) for l in path.read_text().splitlines()]
 predicted=predict(rows,((64 if mode=='payload-v3' else 80)*1000+93)//94)
 seen=set();late=0
 for row in rows:
  key=row['channel'],row['ps']
  if row['action']=='response-issue':seen.add(key)
  if row['action']=='egress-ready' and key in seen:late+=1
 result={'mode':mode,'exact_archived_output':True,'commands':sum(map(len,predicted.values())),
         'same_tick_ready_after_issue':late,'queue_reference_match':True}
 results.append(result);print(result,flush=True)
 (out/(mode+'.events.jsonl.gz')).write_bytes(gzip.compress(path.read_bytes(),mtime=0));path.unlink()
(out/'verdict.json').write_text(json.dumps({'valid':True,'cases':results,'full_long_run':False,'performance_ready':False,'hardware_calibrated':False},indent=2)+'\n')

"""Compiler/index-check equivalence, not an independent physical model oracle."""
import hashlib,json,pathlib,random,subprocess,sys
check,index=map(lambda s:str(pathlib.Path(s).resolve()),sys.argv[1:3]);out=pathlib.Path(sys.argv[3]);out.mkdir(parents=True,exist_ok=True)
rng=random.Random(20261130);results=[]
(out/'verdict.json').write_text(json.dumps({'valid':False}))
for mode in ['service-v2','payload-v3']:
 for size,qd,pages,n in [(256,16,96,128),(4096,16,96,64),(256,1,2050,32)]:
  stem=f'{mode}-{size}-{qd}';addresses=[(rng.choice([0,1024,2048]) if qd==1 else rng.randrange(pages))*4096 for _ in range(n)]
  raw=''.join(f'{a}\n' for a in addresses).encode();(out/(stem+'.input')).write_bytes(raw);obs=[]
  for label,exe in [('check',check),('indexed',index)]:
   r=subprocess.run([exe,str(size),str(qd),str(pages),mode],input=raw,capture_output=True,timeout=180)
   (out/(stem+'.'+label+'.stdout')).write_bytes(r.stdout);(out/(stem+'.'+label+'.stderr')).write_bytes(r.stderr)
   assert r.returncode==0,r.stderr;obs.append((r.stdout,r.stderr))
  assert obs[0]==obs[1],stem
  results.append({'case':stem,'exact_stdout_stderr':True,'sha256':hashlib.sha256(obs[0][0]).hexdigest()})
(out/'verdict.json').write_text(json.dumps({'valid':True,'cases':results,'scope':'same-core CHECK versus indexed execution'},indent=2))
print('PASS: six CHECK/indexed complete trace and digest differentials')

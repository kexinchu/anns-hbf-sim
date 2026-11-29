"""External packed bytes through the full online DeviceDriver path."""
import fractions,gzip,json,os,pathlib,struct,subprocess,sys
from haven_payload_oracle import audit
exe=str(pathlib.Path(sys.argv[1]).resolve());out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
(out/'verdict.json').write_text('{"valid":false,"performance_ready":false}\n')
F=fractions.Fraction
negative=0;cases=[];serial=0
def run(layout,raw,data,query,fault=None):
 global serial
 env=dict(os.environ);env.pop('HAVEN_PAYLOAD_FAULT',None)
 if fault:env['HAVEN_PAYLOAD_FAULT']=fault
 args=[exe,'2','4','10000',layout,str(data),str(query)]
 r=subprocess.run(args,input=raw,text=True,capture_output=True,timeout=90,env=env)
 prefix=out/str(serial);serial+=1
 prefix.with_suffix('.stdout').write_text(r.stdout);prefix.with_suffix('.stderr').write_text(r.stderr)
 prefix.with_suffix('.status.json').write_text(json.dumps(dict(exit_code=r.returncode,args=args,fault=fault))+'\n')
 return r
for layout,dim,size in [('u8-128',128,1),('u8-100',100,1),('f32-768',768,4)]:
 jobs=[[0,1,2,5],[1,3,4,5]] if size==4 else [[0,1,40,41],[2,39,40,41]]
 raw=''.join(' '.join(map(str,row))+'\n' for row in jobs)
 # Signed noninteger binary32 fractions, or full-range uint8. Different from builtin fixture.
 val=lambda i,x:(((i*19+x*7)%251)-125)/16 if size==4 else (i*19+x*7)%251
 q=[val(29,x) for x in range(dim)];vectors=[[val(i,x) for x in range(dim)] for i in range(1024)]
 encode=lambda row:struct.pack('<'+('f' if size==4 else 'B')*len(row),*row)
 data=out/(layout+'.data');query=out/(layout+'.query');data.write_bytes(b''.join(map(encode,vectors)));query.write_bytes(encode(q))
 (out/(layout+'.input')).write_text(raw)
 # These dyadic fractions have exactly representable squared distances; exact rationals suffice.
 refs=[{i:float(sum((F(v)-F(y))**2 for v,y in zip(vectors[i],q))) for i in row} for row in jobs]
 r=run(layout,raw,data,query);assert r.returncode==0,r.stderr
 rows=[json.loads(l) for l in r.stdout.splitlines()];audit(rows,jobs,dim,size,reference_scores=refs)
 for fault in ['drop','wrong_page']:
  r=run(layout,raw,data,query,fault)
  if fault=='drop':assert r.returncode!=0
  else:
   assert r.returncode==0,r.stderr
   try:audit([json.loads(l) for l in r.stdout.splitlines()],jobs,dim,size,reference_scores=refs)
   except AssertionError:pass
   else:raise AssertionError('wrong bytes accepted')
  negative+=1
 for target in [data,query]:
  original=target.read_bytes()
  for changed in [original[:-1],original+b'\x00']:
   bad=out/'bad.bin';bad.write_bytes(changed)
   r=run(layout,raw,bad if target==data else data,bad if target==query else query)
   assert r.returncode!=0 and not r.stdout;negative+=1
 r=run(layout,raw,out/'missing.bin',query);assert r.returncode!=0 and not r.stdout;negative+=1
 cases.append(dict(layout=layout,queries=2,exact=True))
# Query nonfinites fail before admission; candidate nonfinites fail during computation.
for value in [float('nan'),float('inf'),-float('inf')]:
 for location in ['query','data']:
  bad=out/'bad.bin';contents=bytearray((query if location=='query' else data).read_bytes());contents[:4]=struct.pack('<f',value);bad.write_bytes(contents)
  r=run('f32-768',raw,bad if location=='data' else data,bad if location=='query' else query)
  assert r.returncode!=0
  if location=='query':assert not r.stdout
  else:
   events=[json.loads(l) for l in r.stdout.splitlines()]
   assert any(e['event']=='page_done' for e in events)
   assert not any(e['event']=='summary' or (e['event']=='result' and e['job']==0) for e in events)
  negative+=1
report=dict(valid=True,cases=cases,negative_checks=negative,external_files=True,sidecar_bytes=True,wire_payload=False,performance_ready=False)
(out/'verdict.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))

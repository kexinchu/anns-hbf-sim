"""Distinct simultaneous queries sharing candidates and pages; no simulator oracle import."""
import fractions,json,pathlib,struct,subprocess,sys,os
from haven_payload_oracle import audit
exe=str(pathlib.Path(sys.argv[1]).resolve());out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
(out/'verdict.json').write_text('{"valid":false,"performance_ready":false}\n')
negative=0;cases=[];serial=0
for layout,dim,width in [('u8-128',128,1),('u8-100',100,1),('f32-768',768,4)]:
 ids=[0,1,2,3,4,5] if width==4 else [0,1,39,40,41,42]
 jobs=[ids,ids[::-1],ids[2:]+ids[:2]]
 raw=''.join(' '.join(map(str,j))+'\n' for j in jobs)
 val=lambda i,x:(((i*17+x*3)%127)-63)/8 if width==4 else (i*17+x*3)%251
 vectors=[[val(i,x) for x in range(dim)] for i in range(1024)]
 queries=[vectors[ids[j]][:] for j in range(3)]
 pack=lambda row:struct.pack('<'+('f' if width==4 else 'B')*len(row),*row)
 data=out/(layout+'.data');query=out/(layout+'.query');data.write_bytes(b''.join(map(pack,vectors)));query.write_bytes(b''.join(map(pack,queries)))
 (out/(layout+'.input')).write_text(raw)
 refs=[{i:float(sum((fractions.Fraction(v)-fractions.Fraction(q))**2 for v,q in zip(vectors[i],queries[j]))) for i in job} for j,job in enumerate(jobs)]
 def run(blob,slots=2,qd=4,mode='--per-job-queries'):
  global serial
  query.write_bytes(blob)
  args=[exe,str(slots),str(qd),'10000',layout,str(data),str(query)]+([mode] if mode else [])
  env=dict(os.environ);env.pop("HAVEN_PAYLOAD_FAULT",None)
  r=subprocess.run(args,input=raw,text=True,capture_output=True,timeout=90,env=env)
  stem=out/str(serial);serial+=1
  stem.with_suffix('.stdout').write_text(r.stdout);stem.with_suffix('.stderr').write_text(r.stderr)
  stem.with_suffix('.status.json').write_text(json.dumps(dict(exit_code=r.returncode,slots=slots,qd=qd,mode=mode))+'\n')
  return r
 blob=b''.join(map(pack,queries));per_mode=[]
 for slots,qd in [(1,1),(2,4),(3,4)]:
  r=run(blob,slots,qd);assert r.returncode==0,r.stderr
  rows=[json.loads(l) for l in r.stdout.splitlines()]
  results=audit(rows,jobs,dim,width,slots=slots,qd=qd,reference_scores=refs)
  assert all(results[j][0]==[0,ids[j]] for j in range(3));per_mode.append(results)
 assert per_mode[0]==per_mode[1]==per_mode[2]
 # Deliberately duplicate or permute query rows: process succeeds, original oracle must reject.
 for corrupt in [pack(queries[0])*3,b''.join(map(pack,queries[::-1]))]:
  r=run(corrupt);assert r.returncode==0
  try:audit([json.loads(l) for l in r.stdout.splitlines()],jobs,dim,width,reference_scores=refs)
  except AssertionError:negative+=1
  else:raise AssertionError('query cross-contamination accepted')
 for corrupt,mode in [(blob[:-1],'--per-job-queries'),(blob+b'\x00','--per-job-queries'),(pack(queries[0]),'--per-job-queries'),(blob,''),(blob,'--unknown')]:
  r=run(corrupt,mode=mode);assert r.returncode!=0 and not r.stdout;negative+=1
 query.write_bytes(blob)
 cases.append(dict(layout=layout,queries=3,resource_modes=3,exact=True))
report=dict(valid=True,cases=cases,negative_checks=negative,shared_candidates_distinct_queries=True,performance_ready=False)
(out/'verdict.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))

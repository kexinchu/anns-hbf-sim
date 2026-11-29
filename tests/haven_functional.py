"""Byte-wise independent oracle + actual EventLab HostDriver page completion gate."""
import pathlib,sys,json,subprocess,struct,hashlib,random
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from haven_trace import plan,rerank,score_candidates
from haven_selection import select
from haven_pipeline import Resources,schedule
exe=str(pathlib.Path(sys.argv[1]).resolve());out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
results=[];negative=0
rng=random.Random(20261129)
for _ in range(500):
 count=100;dim=rng.choice([1,31,100,128,768,1025]);dtype=rng.choice(['u8','f32']);width=dim*(1 if dtype=='u8' else 4)
 ids=rng.sample(range(count),rng.randint(1,12));pages,spans=plan(ids,count,dim,dtype)
 assert pages==sorted({b//4096 for i in ids for b in range(i*width,(i+1)*width)})
 for i in ids:
  expanded=[p*4096+o+j for p,o,n in spans[i] for j in range(n)]
  assert expanded==list(range(i*width,(i+1)*width))

for name,dim,dtype in [('BIGANN',128,'u8'),('SPACEV',100,'u8'),('Wiki',768,'f32')]:
 count=1024 if len(sys.argv)>3 and sys.argv[3]=='large' else 96;width=dim*(1 if dtype=='u8' else 4)
 db=[[(i*7+j*3)%31 for j in range(dim)] for i in range(count)]
 raw=b''.join(bytes(v) if dtype=='u8' else struct.pack('<'+'f'*dim,*v) for v in db)
 padded=raw+bytes((-len(raw))%4096);query=db[17];ids=list(reversed(range(count))) if count==1024 else [0,1,17,40,41,42,63,81,95];k=100 if count==1024 else 5
 pages,spans=plan(ids,count,dim,dtype)
 # Enumerate every byte independently; no interval-splitting implementation reuse.
 expected=sorted({b//4096 for i in ids for b in range(i*width,(i+1)*width)})
 assert pages==expected
 for i in ids:assert b''.join(padded[p*4096+o:p*4096+o+n] for p,o,n in spans[i])==raw[i*width:(i+1)*width]
 trace=''.join(str(p*4096)+'\n' for p in pages)
 (out/(name+'.input')).write_text(trace)
 r=subprocess.run([exe,'4096','4',str(len(padded)//4096),'payload-v3'],input=trace,text=True,capture_output=True,timeout=120)
 (out/(name+'.jsonl')).write_text(r.stdout);(out/(name+'.stderr')).write_text(r.stderr)
 assert r.returncode==0,r.stderr
 rows=[json.loads(x) for x in r.stdout.splitlines()];done=[x for x in rows if x['kind']=='request']
 def completion_gate(records):
  assert len(records)==len(pages) and {x['id'] for x in records}==set(range(10000,10000+len(pages)))
  assert all(x['complete_ps']>=x['submit_ps'] for x in records)
 completion_gate(done)
 summary=rows[-1];assert summary['kind']=='summary' and summary['requests']==len(pages) and summary['useful_bytes']==4096*len(pages)
 # Sidecar bytes only become available after the corresponding real parent completes.
 fetched={}
 for x in done:
  p=pages[x['id']-10000];fetched[p]=padded[p*4096:(p+1)*4096]
 answer=rerank(query,ids,count,dim,dtype,fetched,k)
 oracle=sorted((sum((query[j]-db[i][j])**2 for j in range(dim)),i) for i in ids)[:k]
 assert answer==oracle
 bounded,network=select(score_candidates(query,ids,count,dim,dtype,fetched),k)
 assert bounded==oracle
 for bad in [done[:-1],done+[done[0]],[dict(x,id=10000) for x in done]]:
  try:completion_gate(bad)
  except AssertionError:negative+=1
  else:raise AssertionError('invalid completions accepted')
 for bad in [{},fetched]:
  bad=bad.copy()
  if bad:bad[pages[0]]=bad[pages[0]][:-1]
  try:rerank(query,ids,count,dim,dtype,bad,k)
  except ValueError:negative+=1
  else:raise AssertionError('invalid bytes accepted')
 for bad_query,bad_k in [(query[:-1],k),(query,0),([float('nan')]*dim,k)]:
  try:rerank(bad_query,ids,count,dim,dtype,fetched,bad_k)
  except ValueError:negative+=1
  else:raise AssertionError('invalid query accepted')
 for bad in [[-1],[count],[True],[1,1],[]]:
  try:plan(bad,count,dim,dtype)
  except ValueError:negative+=1
  else:raise AssertionError('invalid IDs accepted')
 results.append(dict(dataset_shape=name,vector_bytes=width,candidates=len(ids),pages=len(pages),cross_page_vectors=sum(len(v)>1 for v in spans.values()),topk=answer,selection=network,media_elapsed_ps=summary['elapsed_ps'],dim=dim,k=k,exact=True))
assert results[1]['cross_page_vectors']>0 and results[2]['cross_page_vectors']>0
# Replay boundary: external media completion is not fed back into EventLab.
jobs=[dict(id=i,arrival=0,media_ready=(c['media_elapsed_ps']+999)//1000,candidates=c['candidates'],dim=c['dim'],k=c['k'],passes=c['selection']['passes']) for i,c in enumerate(results)]
config=Resources(2,1024,128,32,1,36) # Synthetic fixture only; ticks are ns here.
pipe=schedule(jobs,config)
assert set(pipe['completed'])==set(range(3))
for i,j in enumerate(jobs):assert pipe['completed'][i]>=j['media_ready']
pipe.update(jobs=jobs,resources=vars(config),tick_ps=1000,media_feedback=False,
            returned_topk={str(i):c['topk'] for i,c in enumerate(results)})
(out/'pipeline.json').write_text(json.dumps(pipe,indent=2)+'\n')
(out/'verdict.json').write_text(json.dumps(dict(cases=results,negative_checks=negative,randomized_byte_oracles=500,binary_sha256=hashlib.sha256(pathlib.Path(exe).read_bytes()).hexdigest(),physical_payload_in_eventlab=False,haven_nsp_implemented=False,calibrated=False,performance_ready=False),indent=2)+'\n')
print('PASS: three packed-layout EventLab loops; independent exact top-k; '+str(negative)+' negative checks')

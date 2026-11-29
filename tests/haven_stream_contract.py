"""Page-gated candidate work reference, no production readiness/scheduling helpers."""
import collections,copy,json,os,pathlib,subprocess,sys
exe=str(pathlib.Path(sys.argv[1]).resolve());out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
def audit(rows,jobs,dim,element):
 pages=collections.defaultdict(set);expected={};reserved=set();finished=set();free=0;done={};results=set();last=-1
 for r in rows:
  event=r['event']
  if event=='summary':continue
  j=r['job'];t=r['t'];assert t>=last;last=t
  if event=='page_done':
   assert r['page'] not in pages[j];pages[j].add(r['page'])
   for candidate in jobs[j]:
    key=(j,candidate)
    # Enumerate every vector byte; neither production page formula nor helper used.
    needed={byte//4096 for byte in range(candidate*dim*element,(candidate+1)*dim*element)}
    if key not in expected and needed<=pages[j]:
     start=max(t,free);duration=sum(1000 for _ in range(0,dim,32));free=start+duration
     expected[key]=(t,start,free)
  elif event=='vector_reserve':
   key=(j,r['candidate']);assert key not in reserved;reserved.add(key)
   assert (t,r['start'],r['end'])==expected[key]
  elif event=='vector_compute':
   key=(j,r['candidate']);assert key in reserved and key not in finished;finished.add(key)
   assert t==expected[key][2]
  elif event=='compute':
   assert j not in done and all((j,c) in finished for c in jobs[j]);done[j]=t
   assert t==max(expected[j,c][2] for c in jobs[j])
  elif event=='reserve' and r['stage']=='sort':assert t==done[j]
  elif event=='result':
   assert j in done and j not in results;results.add(j)
   wanted=sorted([sum(((c*7+x*3)%31-(17*7+x*3)%31)**2 for x in range(dim)),c] for c in jobs[j])[:100]
   assert r['topk']==wanted
 assert reserved==finished==set(expected)=={(j,c) for j,ids in enumerate(jobs) for c in ids}
 assert set(done)==results==set(range(len(jobs)))
 assert rows[-1]==dict(event='summary',completed=len(jobs),performance_ready=False)
 return done

def run(name,mode,layout,jobs,slots,qd,fault=None):
 env=dict(os.environ);env.pop('HAVEN_PAYLOAD_FAULT',None)
 if fault:env['HAVEN_PAYLOAD_FAULT']=fault
 raw=''.join(' '.join(map(str,row))+'\n' for row in jobs)
 r=subprocess.run([exe,str(slots),str(qd),mode,layout],input=raw,text=True,capture_output=True,env=env,timeout=120)
 (out/(name+'.input')).write_text(raw);(out/(name+'.jsonl')).write_text(r.stdout);(out/(name+'.stderr')).write_text(r.stderr)
 (out/(name+'.status.json')).write_text(json.dumps({'exit':r.returncode,'mode':mode,'layout':layout,'slots':slots,'page_qd':qd,'fault':fault})+'\n')
 return r
negative=0;overlap=0
for layout,dim,element,jobs in [('u8-100',100,1,[[0,40,41],[41,40,0]]),('u8-128',128,1,[[0,32,64],[64,0,32]]),('f32-768',768,4,[[0,1,2],[2,1,0]])]:
 for slots,qd in [(1,1),(2,4)]:
  name=f'{layout}-{slots}-{qd}';r=run(name,'mac32-stream-v1',layout,jobs,slots,qd);assert r.returncode==0,r.stderr
  rows=list(map(json.loads,r.stdout.splitlines()));audit(rows,jobs,dim,element)
  media={x['job']:x['t'] for x in rows if x['event']=='media_done'}
  overlap+=any(x['t']<media[x['job']] for x in rows if x['event']=='vector_compute')
  for event in ['vector_reserve','vector_compute','compute']:
   bad=copy.deepcopy(rows);next(x for x in bad if x['event']==event)['t']-=1
   try:audit(bad,jobs,dim,element)
   except (AssertionError,KeyError):negative+=1
   else:raise AssertionError('early work accepted')
  bad=[x for x in rows if x['event']!='vector_compute']
  try:audit(bad,jobs,dim,element)
  except (AssertionError,KeyError):negative+=1
  else:raise AssertionError('missing completions accepted')
  batch=run(name+'-batch','mac32-v1',layout,jobs,slots,qd);assert batch.returncode==0
  answers=lambda raw:[(x['job'],x['topk']) for line in raw.splitlines() if (x:=json.loads(line))['event']=='result']
  assert sorted(answers(r.stdout))==sorted(answers(batch.stdout))
assert overlap>0
jobs=[[0,40,41]]
r=run('drop','mac32-stream-v1','u8-100',jobs,1,1,'drop');assert r.returncode!=0 and '"summary"' not in r.stdout;negative+=1
r=run('wrong-page','mac32-stream-v1','u8-100',jobs,1,1,'wrong_page');assert r.returncode==0
try:audit(list(map(json.loads,r.stdout.splitlines())),jobs,100,1)
except AssertionError:negative+=1
else:raise AssertionError('wrong-page results accepted')
report=dict(cases=6,batch_answer_pairs=6,overlap_cases=overlap,negative_checks=negative,hardware_calibrated=False,performance_ready=False)
(out/'verdict.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))

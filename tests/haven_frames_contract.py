"""Independent frame/consumer ledger; retained and in-flight pages share a budget."""
import collections,copy,json,pathlib,subprocess,sys,os
exe=str(pathlib.Path(sys.argv[1]).resolve());out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'scripts'))
from haven_frames_reference import audit
negative=0;cases=[]
for layout,dim,element,ids in [('u8-100',100,1,list(range(130))),('u8-128',128,1,list(range(97))),('f32-768',768,4,list(range(16)))]:
 jobs=[ids,list(reversed(ids))];raw=''.join(' '.join(map(str,j))+'\n' for j in jobs)
 for slots,qd in [(1,1),(2,4)]:
  name=f'{layout}-{slots}-{qd}';answers=[]
  for mode in ('mac32-stream-frames2-v1','mac32-stream-v1'):
   r=subprocess.run([exe,str(slots),str(qd),mode,layout],input=raw,text=True,capture_output=True,timeout=120)
   stem=out/(name+'-'+mode);stem.with_suffix('.jsonl').write_text(r.stdout);stem.with_suffix('.stderr').write_text(r.stderr);stem.with_suffix('.input').write_text(raw)
   stem.with_suffix('.status.json').write_text(json.dumps({'exit':r.returncode,'mode':mode,'slots':slots,'page_qd':qd})+'\n');assert r.returncode==0,r.stderr
   rows=list(map(json.loads,r.stdout.splitlines()));answers.append(sorted((x['job'],x['topk']) for x in rows if x['event']=='result'))
   if mode=='mac32-stream-v1':
    try:audit(rows,jobs,dim,element,slots,qd)
    except AssertionError as exc:assert str(exc)=='frame capacity';negative+=1
    else:raise AssertionError('unbounded trace accepted under two-frame budget')
    continue
   assert audit(rows,jobs,dim,element,slots,qd)==2
   for mutation in ('early_release','duplicate_release','missing_release','wrong_page'):
    bad=copy.deepcopy(rows);idx=next(i for i,x in enumerate(bad) if x['event']=='frame_release')
    if mutation=='early_release':bad[idx]['t']-=1
    elif mutation=='duplicate_release':bad.insert(idx,copy.deepcopy(bad[idx]))
    elif mutation=='missing_release':bad.pop(idx)
    else:bad[idx]['page']+=1000
    try:audit(bad,jobs,dim,element,slots,qd)
    except (AssertionError,KeyError):negative+=1
    else:raise AssertionError('invalid frame ownership accepted')
  assert answers[0]==answers[1];cases.append(name)
for fault in ('drop','wrong_page'):
 env=dict(os.environ,HAVEN_PAYLOAD_FAULT=fault)
 jobs=[[0,40,41]];raw='0 40 41\n'
 r=subprocess.run([exe,'1','4','mac32-stream-frames2-v1','u8-100'],input=raw,text=True,capture_output=True,env=env,timeout=10)
 (out/(fault+'.jsonl')).write_text(r.stdout);(out/(fault+'.stderr')).write_text(r.stderr)
 (out/(fault+'.status.json')).write_text(json.dumps({'exit':r.returncode,'fault':fault})+'\n')
 if fault=='drop':assert r.returncode!=0 and '\"summary\"' not in r.stdout
 else:
  assert r.returncode==0
  try:audit(list(map(json.loads,r.stdout.splitlines())),jobs,100,1)
  except AssertionError:pass
  else:raise AssertionError('wrong payload accepted')
 negative+=1
report={'bounded_cases':cases,'exact_answer_pairs':6,'negative_checks':negative,'per_job_frame_capacity':2,'paper_capacity_validated':False,'performance_ready':False}
(out/'verdict.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))

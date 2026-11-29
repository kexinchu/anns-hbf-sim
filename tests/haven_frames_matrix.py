"""Held-out scheduling combinations; no fitted parameters or performance claim."""
import copy,gzip,json,os,pathlib,random,subprocess,sys
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from haven_frames_reference import audit
exe=str(pathlib.Path(sys.argv[1]).resolve());out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
(out/'verdict.json').write_text('{"valid":false,"performance_ready":false}\n')
(out/'execution.json').write_text(json.dumps({'per_case_cpu_wall_limit_seconds':600,'simulation_protocol_unchanged':True})+'\n')
rng=random.Random(20261129);cases=[];negative=0
for layout,dim,element in [('u8-100',100,1),('u8-128',128,1),('f32-768',768,4)]:
 for count,slots,qd in [(3,1,1),(8,2,2),(8,4,8),(32,32,64)]:
  name=f'{layout}-{count}-{slots}-{qd}'
  jobs=[rng.sample(range(192),[1,2,7,33][j%4]) for j in range(count)]
  # Explicit cross-page vectors and distinct pages, then random sparse overlap.
  jobs[0]=[40,41,81] if dim==100 else ([31,32,63] if dim==128 else [1,2,5])
  raw=''.join(' '.join(map(str,j))+'\n' for j in jobs);(out/(name+'.input')).write_text(raw)
  answers=[]
  for mode in ['mac32-stream-frames2-v1','mac32-v1']:
   stem=out/(name+'-'+mode)
   try:
    r=subprocess.run([exe,str(slots),str(qd),mode,layout],input=raw,text=True,capture_output=True,timeout=600,env={k:v for k,v in os.environ.items() if k!='HAVEN_PAYLOAD_FAULT'})
   except subprocess.TimeoutExpired as err:
    def raw_bytes(value):return value.encode() if isinstance(value,str) else (value or b'')
    stem.with_suffix('.jsonl.gz').write_bytes(gzip.compress(raw_bytes(err.stdout),mtime=0));stem.with_suffix('.stderr').write_bytes(raw_bytes(err.stderr))
    stem.with_suffix('.status.json').write_text(json.dumps({'exit':None,'timed_out':True,'cpu_wall_limit_seconds':600,'mode':mode,'slots':slots,'page_qd':qd,'jobs':count})+'\n')
    raise
   stem.with_suffix('.jsonl.gz').write_bytes(gzip.compress(r.stdout.encode(),mtime=0));stem.with_suffix('.stderr').write_text(r.stderr)
   stem.with_suffix('.status.json').write_text(json.dumps({'exit':r.returncode,'mode':mode,'slots':slots,'page_qd':qd,'jobs':count})+'\n')
   assert r.returncode==0,r.stderr
   rows=list(map(json.loads,r.stdout.splitlines()));answers.append(sorted((x['job'],x['topk']) for x in rows if x['event']=='result'))
   if mode!='mac32-stream-frames2-v1':continue
   peak=audit(rows,jobs,dim,element,slots,qd);assert peak<=2
   for event in ['submit','page_done','vector_compute']:
    bad=copy.deepcopy(rows);i=next(i for i,x in enumerate(bad) if x['event']==event)
    if event=='submit':bad.pop(i)
    elif event=='page_done':bad.insert(i,copy.deepcopy(bad[i]))
    else:bad[i]['candidate']=2048
    try:audit(bad,jobs,dim,element,slots,qd)
    except (AssertionError,KeyError,IndexError):negative+=1
    else:raise AssertionError('corrupt scheduling trace accepted')
  assert answers[0]==answers[1]
  cases.append({'case':name,'jobs':count,'slots':slots,'page_qd':qd,'peak_frames':peak,'batch_answers_equal':True})
report={'valid':True,'seed':20261129,'cases':cases,'negative_checks':negative,'hardware_calibrated':False,'paper_curve_reproduced':False,'performance_ready':False}
(out/'verdict.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))

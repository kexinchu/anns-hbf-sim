"""Joint cache preparation, shared link and multi-job frame ownership checks."""
import copy,gzip,json,os,pathlib,random,subprocess,sys
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from haven_frames_reference import audit
exe=str(pathlib.Path(sys.argv[1]).resolve());out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
(out/'verdict.json').write_text('{"valid":false,"performance_ready":false}\n')
rng=random.Random(20261130);cases=[];negative=0
for layout,dim,element,count,slots,qd in [(l,d,e,n,s,q) for l,d,e in [('u8-100',100,1),('u8-128',128,1),('f32-768',768,4)] for n,s,q in [(8,4,8),(32,32,64)]]:
 for scenario in ['resident','turnover']:
  jobs=[[0] for _ in range(count)] if scenario=='resident' else [rng.sample(range(192),7) for _ in range(count)]
  if scenario=='turnover':jobs[0]=[40,41,81] if dim==100 else ([31,32,63] if dim==128 else [1,2,5])
  raw=''.join(' '.join(map(str,row))+'\n' for row in jobs)
  name=f'{layout}-{scenario}-{count}-{slots}-{qd}';(out/(name+'.input')).write_text(raw);answers=[];measurements=[]
  for warm in [False,True]:
   stem=out/(name+('-preread' if warm else '-cold'))
   env={k:v for k,v in os.environ.items() if not k.startswith('HAVEN_')}
   env.update(HAVEN_DIAGNOSTICS='1',HAVEN_STAGE_LINK_MODEL='packed-v1',HAVEN_STAGE_LINK_GBPS='47')
   if warm:env['HAVEN_CACHE_PREP']='read-pages-v1'
   try:r=subprocess.run([exe,str(slots),str(qd),'mac32-stream-frames2-v1',layout],input=raw,text=True,capture_output=True,timeout=180,env=env)
   except subprocess.TimeoutExpired as err:
    def data(v):return v.encode() if isinstance(v,str) else (v or b'')
    stem.with_suffix('.stdout.gz').write_bytes(gzip.compress(data(err.stdout),mtime=0));stem.with_suffix('.stderr').write_bytes(data(err.stderr));stem.with_suffix('.status.json').write_text('{"exit":null,"timed_out":true}\n');raise
   stem.with_suffix('.stdout.gz').write_bytes(gzip.compress(r.stdout.encode(),mtime=0));stem.with_suffix('.stderr').write_text(r.stderr);stem.with_suffix('.status.json').write_text(json.dumps(dict(exit=r.returncode,timed_out=False))+'\n')
   assert r.returncode==0,r.stderr
   rows=list(map(json.loads,r.stdout.splitlines()));profile=dict(stage_link_model='packed-v1',stage_link_gbps=47)
   peak=audit(rows,jobs,dim,element,slots=slots,qd=qd,**profile);assert peak<=2
   answers.append(sorted((x['job'],x['topk']) for x in rows if x['event']=='result'))
   d=json.loads(r.stderr);senses=d['actions'].get('sense-issue',0)
   if scenario=='resident':assert senses==(0 if warm else 1)
   unique_pages={b//4096 for row in jobs for i in row for b in range(i*dim*element,(i+1)*dim*element)}
   if warm:assert d['model']['preread_pages']==len(unique_pages) and d['model']['timing_origin']=='after-page-preread'
   assert d['actions'].get('program-issue',0)==0
   active=pending=peak_active=peak_pending=0
   for x in rows:
    active+=(x['event']=='admit')-(x['event']=='release')
    pending+=(x['event']=='submit')-(x['event']=='page_done')
    peak_active=max(peak_active,active);peak_pending=max(peak_pending,pending)
   assert active==pending==0 and peak_active==slots and peak_pending<=qd
   if scenario=='turnover':assert len(unique_pages)>4 and senses>0 and peak_pending>=2
   measurements.append(dict(peak_active_jobs=peak_active,peak_pending_pages=peak_pending,preparation='read-pages-v1' if warm else 'none',sense_operations=senses,unique_pages=len(unique_pages),peak_frames=peak))
   for ev in ['page_done','frame_release']:
    bad=copy.deepcopy(rows);x=next(x for x in bad if x['event']==ev);x['job']=(x['job']+1)%len(jobs)
    try:audit(bad,jobs,dim,element,slots=slots,qd=qd,**profile)
    except (AssertionError,KeyError):negative+=1
    else:raise AssertionError('cross-job ownership corruption accepted')
  assert answers[0]==answers[1]
  cases.append(dict(layout=layout,scenario=scenario,jobs=count,slots=slots,page_qd=qd,measurements=measurements,exact_answers=True))
report=dict(valid=True,cases=cases,negative_checks=negative,hardware_calibrated=False,paper_curve_reproduced=False,performance_ready=False)
(out/'verdict.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))

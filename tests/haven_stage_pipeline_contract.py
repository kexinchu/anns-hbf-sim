"""Joint lifecycle/link audit with archived full-path executions."""
import copy,json,pathlib,sys
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from haven_frames_reference import audit
from haven_stage_link_contract import audit as link_audit
jobs=[list(range(n)) for n in [1,33,101]];positive=negative=0
for layout,dim,element in [('u8-100',100,1),('u8-128',128,1),('f32-768',768,4)]:
 for rate in [1,47,1000000]:
  stem=f'{layout}-mac32-stream-frames2-v1-{rate}'
  base=ROOT/'calibration/haven-stage-link-v1'
  assert json.loads((base/(stem+'.status.json')).read_text())['exit']==0
  rows=list(map(json.loads,(base/(stem+'.stdout')).read_text().splitlines()))
  kw=dict(stage_link_model='packed-v1',stage_link_gbps=rate)
  audit(rows,jobs,dim,element,**kw);positive+=1
  # Link-only accounting cannot detect early/late frame reclamation or MAC work.
  for event in ['frame_release','vector_compute','media_done']:
   bad=copy.deepcopy(rows);next(r for r in bad if r['event']==event)['t']+=1
   link_audit(bad,[1,33,101],dim,rate)
   try:audit(bad,jobs,dim,element,**kw)
   except AssertionError:negative+=1
   else:raise AssertionError('combined pipeline corruption accepted')
  bad=copy.deepcopy(rows)
  next(r for r in bad if r['event']=='vector_compute')['candidate']=2048
  link_audit(bad,[1,33,101],dim,rate)
  try:audit(bad,jobs,dim,element,**kw)
  except AssertionError:negative+=1
  else:raise AssertionError('unreserved candidate accepted')
  # Wrong explicit profile must not get silently inferred from observed durations.
  try:audit(rows,jobs,dim,element)
  except AssertionError:negative+=1
  else:raise AssertionError('legacy profile accepted byte-accounted trace')
for kw in [dict(stage_link_gbps=47),dict(stage_link_model='other',stage_link_gbps=47)]+[
 dict(stage_link_model='packed-v1',stage_link_gbps=v) for v in [None,0,-1,True,47.0,1000001]]:
 try:audit(rows,jobs,dim,element,**kw)
 except AssertionError:negative+=1
 else:raise AssertionError('invalid frozen model accepted')
print(json.dumps(dict(valid=True,full_pipeline_cases=positive,negative_checks=negative,
 link_only_accepts_corrupt_pipeline=36,fit_performed=False,performance_ready=False,
 scope='joint lifecycle and link scheduling; observed media completion, not physical readiness oracle')))

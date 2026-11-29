import copy,json,pathlib,sys
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from haven_frames_reference import audit
negative=0
for layout,dim,element,ids in [('u8-100',100,1,list(range(130))),('u8-128',128,1,list(range(97))),('f32-768',768,4,list(range(16)))]:
 jobs=[ids,ids[::-1]]
 for slots,qd in [(1,1),(2,4)]:
  rows=list(map(json.loads,(ROOT/f'calibration/haven-frames-v1/{layout}-{slots}-{qd}-mac32-stream-frames2-v1.jsonl').read_text().splitlines()))
  assert audit(rows,jobs,dim,element,slots,qd)==2
  mutants=[]
  for event in ('admit','ingress','compute','sort','egress','result','release','media_done'):
   mutants.append([r for r in rows if r['event']!=event])
  for stage in ('ingress','sort','egress'):
   mutants.append([r for r in rows if not(r['event']=='reserve' and r['stage']==stage)])
  bad=copy.deepcopy(rows);bad[1]['event']='unmodeled';mutants.append(bad)
  mutants.append(rows[:-1])
  for bad in mutants:
   try:audit(bad,jobs,dim,element,slots,qd)
   except (AssertionError,KeyError,IndexError):negative+=1
   else:raise AssertionError('incomplete pipeline accepted')
print(f'PASS: 6 complete pipeline traces; {negative} missing-stage/unknown/terminal negatives')

# The first eligibility timestamp is immutable across later vector completions.
# Recorded production trace with one release delayed until the next vector ends.
rows=list(map(json.loads,(ROOT/'calibration/haven-release-deadline-v1/delayed-release.jsonl').read_text().splitlines()))
try:audit(rows,[list(range(97)),list(range(97))[::-1]],128,1)
except AssertionError:pass
else:raise AssertionError('overwritten first release deadline accepted')
print('PASS: delayed page retirement rejected at first eligibility deadline')

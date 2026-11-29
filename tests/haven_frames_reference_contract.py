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

# Reordering same-time submissions changes FIFO behavior without exceeding QD.
fifo_negatives=0
for layout,dim,element,n in [('u8-100',100,1,130),('u8-128',128,1,97),('f32-768',768,4,16)]:
 rows=list(map(json.loads,(ROOT/f'calibration/haven-frames-v1/{layout}-2-4-mac32-stream-frames2-v1.jsonl').read_text().splitlines()))
 positions=[i for i,r in enumerate(rows) if r['event']=='submit']
 a,b=positions[:2];assert rows[a]['t']==rows[b]['t']
 rows[a],rows[b]=rows[b],rows[a]
 try:audit(rows,[list(range(n)),list(range(n))[::-1]],dim,element)
 except AssertionError:fifo_negatives+=1
 else:raise AssertionError('same-time FIFO reorder accepted')
print(f'PASS: {fifo_negatives} same-time page submission FIFO negatives')

# Preserve the all-ready-at-origin arrival protocol and input-order admission.
rows=list(map(json.loads,(ROOT/'calibration/haven-frames-v1/u8-128-2-4-mac32-stream-frames2-v1.jsonl').read_text().splitlines()))
jobs=[list(range(97)),list(range(97))[::-1]]
shifted=copy.deepcopy(rows)
for row in shifted:
 for key in ('t','start','end'):
  if key in row:row[key]+=1
swapped=copy.deepcopy(rows)
for row in swapped:
 if 'job' in row:row['job']=1-row['job']
for bad,inputs in [(shifted,jobs),(swapped,jobs[::-1])]:
 try:audit(bad,inputs,128,1)
 except AssertionError:pass
 else:raise AssertionError('arrival origin or admission FIFO violated')
print('PASS: shifted arrival origin and reversed admission rejected')

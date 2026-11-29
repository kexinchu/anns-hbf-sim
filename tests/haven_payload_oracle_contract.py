"""Replay real positive traces and reject independent structural corruptions."""
import copy,json,pathlib,subprocess,sys,tempfile
from haven_payload_oracle import audit
root=pathlib.Path(__file__).resolve().parents[1]
archive=root/'calibration/haven-payload-state-v1/online-payload'
jobs=[[0,17,40,41,42,81,95],list(reversed(range(257)))];rejected=0
for layout,dim,size in [('u8-128',128,1),('u8-100',100,1),('f32-768',768,4)]:
 rows=[json.loads(l) for l in (archive/(layout+'.jsonl')).read_text().splitlines()];audit(rows,jobs,dim,size)
 variants=[rows[:-1],rows+[rows[-1]],rows[:-1]+[dict(event='summary',completed=2,performance_ready=True)]]
 for event in ['admit','reserve','ingress','media_done','compute','sort','egress','result','release']:
  i=next(i for i,r in enumerate(rows) if r['event']==event)
  variants.append(rows[:i]+rows[i+1:])
  variants.append(rows[:i]+[rows[i]]+rows[i:])
 bad=copy.deepcopy(rows);bad[1]['event']='unknown';variants.append(bad)
 bad=copy.deepcopy(rows);next(r for r in bad if r['event']=='page_done')['t']=-1;variants.append(bad)
 bad=copy.deepcopy(rows);next(r for r in bad if r['event']=='result')['topk'][0][0]+=1;variants.append(bad)
 bad=copy.deepcopy(rows);next(r for r in bad if r['event']=='reserve')['end']+=1;variants.append(bad)
 bad=copy.deepcopy(rows);next(r for r in bad if r['event']=='submit')['page']=99999;variants.append(bad)
 # Preserve stage duration and causality, but overlap the shared ingress link.
 bad=copy.deepcopy(rows)
 target=next(r for r in bad if r['event']=='reserve' and r['job']==1 and r['stage']=='ingress')
 target['start']=0;target['end']=1000
 next(r for r in bad if r['event']=='ingress' and r['job']==1)['t']=1000
 variants.append(bad)
 for bad in variants:
  try:audit(bad,jobs,dim,size)
  except (AssertionError,KeyError,IndexError):rejected+=1
  else:raise AssertionError('corrupted trace accepted')
 # Wrong page faults exited successfully but must never pass the numerical oracle.
 wrong=[json.loads(l) for l in (archive/(layout+'-wrong_page.jsonl')).read_text().splitlines()]
 try:audit(wrong,jobs,dim,size)
 except AssertionError:rejected+=1
 else:raise AssertionError('wrong payload accepted')
# A failed fresh run must invalidate a prior success in the same directory.
with tempfile.TemporaryDirectory() as folder:
 p=pathlib.Path(folder)/'verdict.json';p.write_text('{"valid":true,"cases":["old-success"]}')
 result=subprocess.run([sys.executable,str(root/'tests/haven_online_payload.py'),'/usr/bin/false',folder],capture_output=True,text=True,timeout=10)
 assert result.returncode!=0
 verdict=json.loads(p.read_text());assert verdict['valid'] is False and 'cases' not in verdict
print(json.dumps(dict(positive_layouts=3,rejected_corruptions=rejected,stale_success_invalidated=True,performance_ready=False)))

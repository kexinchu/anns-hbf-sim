"""Audit reported work from expansion traces; does not certify hardware timing."""
import pathlib,json,sys,copy

def audit(report,traces):
 for row,t in zip(report['queries'],traces):
  seen=set();count=0
  for s in t['steps']:
   f=s['frontier'];assert len(f)==len(set(f)) and not seen.intersection(f)
   seen.update(f);count+=len(f)
  assert count==row['rounds'] and count<=256
  assert row['search_batches']==len(t['steps'])
  assert row['distance_evaluations']==4+sum(len(s['new']) for s in t['steps'])
  assert len(t['answer'])==10 and len(set(t['answer']))==10
 assert report['all_step_traces_match'] and not report['hardware_calibrated']

p=pathlib.Path(sys.argv[1]);r=json.loads((p/'report.json').read_text());ts=[json.loads((p/f"query-{v['query_id']}.json").read_text()) for v in r['queries']];audit(r,ts)
for key in ['rounds','search_batches','distance_evaluations']:
 bad=copy.deepcopy(r);bad['queries'][0][key]+=1
 try:audit(bad,ts)
 except AssertionError:pass
 else:raise AssertionError('mutation accepted: '+key)
print(json.dumps({'queries':len(ts),'negative_mutations_rejected':3,'hardware_accepted':False}))

import json,collections,importlib.util
from pathlib import Path
P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('model',P/'analyze.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
rows=json.loads((P/'per_query.json').read_text());cross=collections.defaultdict(list)
for r in rows:cross[(r['query'],r['extra'],r['rule'],r['budget'])].append(r)
paired=0
for rr in cross.values():
 if len(rr)==2:
  assert rr[0]['ids']==rr[1]['ids'] and rr[0]['rounds']==rr[1]['rounds'];paired+=1
seen=set();checks=0
for split in ('tune','test'):
 for l in (P/split/'traces.jsonl').open():
  w=json.loads(l);key=(w['extra'],w['rule'],w['overlap'])
  if key in seen or len(w['pages'])<max(1,w['extra']):continue
  seen.add(key)
  for lat,bw,qd,banks in [(20,3000,256,512),(3,3000,2,4),(50,10,1,1)]:
   a=m.pipeline(w,w['overlap'],lat,bw,qd,banks)[0];b=m.pipeline_reference(w,w['overlap'],lat,bw,qd,banks)[0]
   assert abs(a-b)<1e-7;checks+=1
# Preserved serial-selector diagnostic: optimized scores must not change results.
def load_runs(path):
 out={}
 for line in path.open():
  r=json.loads(line)
  if r['query']==80 and r['rep']==0:out[(r['extra'],r['rule'],r['overlap'],r['budget'])]=r
 return out
old=load_runs(P/'serial-centroid-diagnostic/runs.jsonl');new=load_runs(P/'tune/runs.jsonl')
for k in old.keys()&new.keys():assert old[k]['ids']==new[k]['ids'] and old[k]['rounds']==new[k]['rounds']
result=dict(overlap_answer_pairs=paired,model_scenarios=checks,model_configs=len(seen),parallel_selector_equivalence=len(old.keys()&new.keys()))
(P/'final_audit.json').write_text(json.dumps(result,indent=2));print(result)

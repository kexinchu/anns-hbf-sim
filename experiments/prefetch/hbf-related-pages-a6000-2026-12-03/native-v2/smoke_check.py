import json
from pathlib import Path
p=Path(__file__).resolve().parent
new=list(map(json.loads,(p/'smoke.jsonl').read_text().splitlines()))
old=list(map(json.loads,(p.parent/'hbf-related-pages-followup-2026-12-03/traces.jsonl').read_text().splitlines()))
assert len(new)==18
for r in new:
 rule={0:'none',1:'count',3:'centroid'}[r['rule']]
 ref=next(z for z in old if (z['width'],z['extra'],z['rule'],z['query'])==(r['width'],r['extra'],rule,r['query']))
 assert r['ids']==ref['ids']
 assert [set(x['pages']) for x in r['rounds']]==[set(x['pages']) for x in ref['rounds']]
(p/'smoke_audit.json').write_text(json.dumps(dict(cases=18,ids_match=True,round_page_sets_match=True,reference_queries=[48,49])))
print('18 smoke cases match independent CPU reference')

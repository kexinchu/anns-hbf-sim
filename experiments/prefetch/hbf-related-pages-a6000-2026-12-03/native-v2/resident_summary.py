import json,collections,statistics
from pathlib import Path
p=Path(__file__).resolve().parent;groups=collections.defaultdict(list)
import itertools
files=[x.open() for x in [p/'runs.jsonl',p/'wide_related_runs.jsonl'] if x.exists()]
for line in itertools.chain.from_iterable(files):
  r=json.loads(line)
  if r['rep']==0:continue
  k=(r['tile'],r['beam'],r['width'],r['extra'],r['rule'],'tune' if r['query']<112 else 'validation')
  groups[k].append(dict(recall=r['recall'],wall_ms=r['wall_us']/1000,pages=r['pages'],rounds=len(r['rounds'])))
out=[dict(config=list(k[:5]),split=k[5],**{m:statistics.mean(r[m] for r in rr) for m in ['recall','wall_ms','pages','rounds']}) for k,rr in groups.items()]
(p/'resident_summary.json').write_text(json.dumps(out,indent=2))
for target in [.95,.97,.98,.99]:
 for family in ['wide','related','overlap_wide','overlap_related']:
  cand=[r for r in out if r['split']=='tune' and r['recall']>=target and bool(r['config'][3])==family.endswith('related') and bool(r['config'][0])==family.startswith('overlap')]
  if not cand:continue
  w=min(cand,key=lambda r:r['wall_ms']);v=next(r for r in out if r['config']==w['config'] and r['split']=='validation');print(target,family,v)

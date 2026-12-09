"""Freeze diagnostic validation if no configuration meets the recall gate."""
import json
from pathlib import Path
P=Path(__file__).resolve().parent
rows=json.loads((P/'tune/summary.json').read_text())+json.loads((P/'extended-tune/summary.json').read_text())
rows=[r for r in rows if r['split']=='tune' and r['queries']==16]
good=[r for r in rows if r['recall']>=.95]
chosen=[]
for label,accept in [('baseline',lambda r:r['extra']==0)]+[(f'rule{rule}',lambda r,rule=rule:r['extra']==16 and r['rule']==rule and not r['overlap']) for rule in range(4)]:
 cs=[r for r in rows if accept(r) and (good or r['budget']==8192)];qualified=[r for r in cs if r['recall']>=.95]
 choice=min(qualified,key=lambda r:r['model_20_us']) if qualified else min(cs,key=lambda r:(-r['recall'],r['model_20_us']))
 chosen.append(dict(label=label,qualified=bool(qualified),choice=choice))
centroid=next(r['choice'] for r in chosen if r['label']=='rule2')
cs={(r['choice']['extra'],r['choice']['rule'],r['choice']['overlap']):r['choice']['budget'] for r in chosen}
cs[(16,2,1)]=centroid['budget']
(P/'validation.cfg').write_text(''.join(f'{ex} {rule} {ov} {b}\n' for (ex,rule,ov),b in sorted(cs.items())))
(P/'frozen_selection.json').write_text(json.dumps(dict(any_qualified=bool(good),choices=chosen),indent=2))
print('Qualified tuning points:',len(good));print((P/'validation.cfg').read_text())

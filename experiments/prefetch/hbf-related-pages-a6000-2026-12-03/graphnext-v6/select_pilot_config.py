import json
from pathlib import Path
P=Path(__file__).resolve().parent
rows=json.loads((P/'tune/summary.json').read_text())+json.loads((P/'tune48/summary.json').read_text());out=[]
for k in range(5):
 for o in (0,1):
  if not k and o:continue
  valid=[r for r in rows if r['extra']==k and r['overlap']==o and r['queries']==8 and r['recall']>=.95]
  if not valid:raise RuntimeError(('no qualified tuning config',k,o))
  choice=min(valid,key=lambda r:r['wall_us'])
  if o:
   base=next(r for r in out if r['extra']==k and not r['overlap'])
   choice=next(r for r in rows if r['extra']==k and r['overlap']==1 and r['beam']==base['beam'])
   assert choice['recall']>=.95
  out.append(choice)
(P/'selected.cfg').write_text(''.join(f"{r['beam']} {r['extra']} {r['overlap']}\n" for r in out))
(P/'selection.json').write_text(json.dumps(out,indent=2));print((P/'selected.cfg').read_text())

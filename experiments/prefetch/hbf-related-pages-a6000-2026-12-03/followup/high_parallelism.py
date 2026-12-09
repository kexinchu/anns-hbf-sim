"""Additional assumed-device scenario. Run after search.py and bench.py."""
import json
from pathlib import Path
import model as m
P=Path(__file__).resolve().parent
rows=[json.loads(l) for l in (P/'traces.jsonl').read_text().splitlines()]
b=json.loads((P/'full_compute.json').read_text());out=[]
for c in sorted(set((r['width'],r['extra'],r['rule']) for r in rows)):
 for tile in [256,512,1024,2048,4096]:
  for overlap in [False,True]:
   for split in ['tune','validation']:
    rr=[r for r in rows if (r['width'],r['extra'],r['rule'])==c and r['split']==split]
    out.append(dict(config=list(c),tile=tile,overlap=overlap,split=split,**m.aggregate([m.run(r,b,tile,overlap,qd=16384,banks=32768) for r in rr])))
(P/'high_parallelism.json').write_text(json.dumps(out,indent=2))

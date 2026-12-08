from pathlib import Path
import json,hashlib,os
P=Path(__file__).resolve().parent
BASE=P.parents[5]
assert BASE.name=='Ongoing-Idea',BASE
rows=[json.loads(l) for l in (P/'manifest.jsonl').read_text().splitlines()]
errors=[]
for r in rows:
 p=BASE/r['source'];h=hashlib.sha256()
 if not p.is_file() or p.is_symlink():errors.append([r['source'],'missing or symlink']);continue
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 if p.stat().st_size!=r['bytes'] or h.hexdigest()!=r['sha256']:errors.append([r['source'],'size/hash mismatch'])
 if r['target']!='experiments/gpu-execution/'+r['source']:errors.append([r['source'],'target mapping'])
assert len({r['source'] for r in rows})==len(rows)
result={'files_verified':len(rows),'errors':errors,'pass':not errors,'scope':'Independent reread SHA256/size/target/uniqueness; no original scripts executed'}
print(json.dumps(result,indent=2));(P/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
assert not errors

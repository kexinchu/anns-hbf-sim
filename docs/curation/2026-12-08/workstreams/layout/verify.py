"""Read-only manifest coverage/hash/AST checks; no original files are written."""
from pathlib import Path
import json,hashlib,ast,os
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[5]
rows=[json.loads(x) for x in (HERE/'manifest.jsonl').read_text().splitlines()]
excluded={x['source'] for x in json.loads((HERE/'exclusions.json').read_text())}
actual=set()
for root in [ROOT/'trace-page-layout-10m-2026-12-03',*ROOT.glob('hbf-blockgraph-*')]:
 for base,dirs,files in os.walk(root,followlinks=False):
  dirs[:]=[d for d in dirs if str((Path(base)/d).relative_to(ROOT)) not in excluded]
  for n in files:
   s=str((Path(base)/n).relative_to(ROOT))
   if s not in excluded:actual.add(s)
assert len(rows)==len({r['source'] for r in rows})
assert actual=={r['source'] for r in rows},actual.symmetric_difference({r['source'] for r in rows})
for r in rows:
 p=ROOT/r['source'];assert p.is_file() and p.stat().st_size==r['bytes']
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 assert h.hexdigest()==r['sha256'],r['source']
 assert r['target']=='experiments/layout/'+r['source']
 assert not any(x.startswith('single-query-') for x in Path(r['source']).parts)
 if p.suffix=='.py':ast.parse(p.read_text())
 if r['bytes']>=10*2**20:assert r['action']=='external-artifact'
 if p.suffix in {'.log','.so','.cubin','.nsys-rep','.ncu-rep'}:assert r['action']=='external-artifact'
print(json.dumps({'pass':True,'files':len(rows),'bytes':sum(r['bytes'] for r in rows),'checks':['scope-coverage','unique-sources','file-existence','size','sha256','target','python-ast','large-artifact-policy','log-binary-policy'],'not_run':['search','GPU','historical-acceptance','remote-verification']}))

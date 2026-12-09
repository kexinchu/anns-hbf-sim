from pathlib import Path
import hashlib,json
root=Path('/Users/kexin.chu/Github/paper-manager/Ongoing-Idea')
out=Path(__file__).resolve().parent
rows=[json.loads(s) for s in (out/'manifest.jsonl').read_text().splitlines()]
assert len({r['source'] for r in rows})==len(rows)
assert len({r['target'] for r in rows})==len(rows)
for r in rows:
 p=root/r['source'];assert p.is_file() and not p.is_symlink(),r['source']
 assert p.stat().st_size==r['bytes'],r['source']
 h=hashlib.sha256()
 with p.open('rb') as f:
  while b:=f.read(4*1024*1024):h.update(b)
 assert h.hexdigest()==r['sha256'],r['source']
 assert r['target']=='experiments/baselines/'+r['source']
 assert r['action'] in {'keep-code','keep-evidence','archive-invalid','external-artifact','exclude-generated','review-required'}
print(json.dumps({'files_verified':len(rows),'bytes_verified':sum(r['bytes'] for r in rows),'status':'pass'}))

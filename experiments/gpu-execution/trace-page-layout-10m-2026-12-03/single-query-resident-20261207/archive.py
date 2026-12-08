from pathlib import Path
import hashlib,json,tarfile
P=Path(__file__).resolve().parent
files=[];omitted={}
for f in sorted(P.rglob('*')):
 if not f.is_file() or any(s in f.relative_to(P).parts for s in ['cupy','cuda','__pycache__','mplcache']):continue
 if f.name in ['evidence.tgz','REMOTE_SHA256.json','OMITTED_INPUTS.json']:continue
 if f.name.endswith('_payload.npy') and f.name!='B_0_payload.npy':
  omitted[str(f.relative_to(P))]=dict(bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest());continue
 files.append(f)
(P/'OMITTED_INPUTS.json').write_text(json.dumps(omitted,indent=2));files.append(P/'OMITTED_INPUTS.json')
hashes={str(f.relative_to(P)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files};(P/'REMOTE_SHA256.json').write_text(json.dumps(hashes,indent=2));files.append(P/'REMOTE_SHA256.json')
with tarfile.open(P/'evidence.tgz','w:gz') as t:
 for f in files:t.add(f,arcname=str(f.relative_to(P)))
print(json.dumps(dict(files=len(hashes),archive_bytes=(P/'evidence.tgz').stat().st_size,sha256=hashlib.sha256((P/'evidence.tgz').read_bytes()).hexdigest())),flush=True)

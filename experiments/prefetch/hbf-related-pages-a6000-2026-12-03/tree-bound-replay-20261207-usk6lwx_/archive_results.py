from pathlib import Path
import hashlib,json,tarfile
def digest(f):
 h=hashlib.sha256()
 with f.open('rb') as stream:
  for block in iter(lambda:stream.read(1048576),b''):h.update(block)
 return h.hexdigest()
p=Path(__file__).resolve().parent
assert 'ALL_PASS' in (p/'run.log').read_text()
files=sorted(f for f in p.rglob('*') if f.is_file() and not f.is_symlink() and f.name not in ('RAW.tar.gz','MANIFEST.json') and '__pycache__' not in f.parts)
manifest={str(f.relative_to(p)):{'bytes':f.stat().st_size,'sha256':digest(f)} for f in files}
(p/'MANIFEST.json').write_text(json.dumps(manifest,indent=2))
with tarfile.open(p/'RAW.tar.gz','w:gz',compresslevel=3) as t:
 for f in files+[p/'MANIFEST.json']:t.add(f,arcname=str(f.relative_to(p)),recursive=False)
print('ARCHIVE_SHA256',digest(p/'RAW.tar.gz'),flush=True)

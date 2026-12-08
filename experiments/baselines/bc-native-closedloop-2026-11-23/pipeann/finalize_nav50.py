from pathlib import Path
import json,tarfile,hashlib
p=Path('/home/kec23008/bc-native-closedloop-20261123/pipeann');d=p/'nav50'
src=d/'NAV25_MANIFEST.json';dst=d/'NAV50_MANIFEST.json'
assert src.exists() and not dst.exists();src.rename(dst)
m=json.loads(dst.read_text())
for e in m['files']:
 f=d/e['path'];assert f.stat().st_size==e['bytes'] and hashlib.sha256(f.read_bytes()).hexdigest()==e['sha256']
with tarfile.open(p/'pipeann-nav50.tar.gz','w:gz') as t:
 for f in [d/e['path'] for e in m['files']]+[dst]:t.add(f,arcname=f.name)
a=p/'pipeann-nav50.tar.gz'
print(json.dumps({'sample_count':m['sample_count'],'bytes':a.stat().st_size,'sha256':hashlib.sha256(a.read_bytes()).hexdigest()},indent=2))

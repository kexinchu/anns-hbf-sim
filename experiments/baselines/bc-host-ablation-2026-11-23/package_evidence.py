#!/usr/bin/env python3
"""Archive completed host experiments, excluding rebuildable large training vectors."""
import hashlib,json,tarfile
from pathlib import Path
p=Path('/home/kec23008/bc-native-closedloop-20261123/host-ablation-v1')
out=p/'host-final-evidence.tar.gz'
assert not out.exists()
files=[]
for f in sorted(p.rglob('*')):
    if not f.is_file() or f.suffix=='.gz' or f.name.startswith('train-nav50-part') or 'bin' in f.relative_to(p).parts:continue
    files.append(f)
manifest=[dict(path=str(f.relative_to(p)),bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest()) for f in files]
mp=p/'evidence-manifest.json';assert not mp.exists();mp.write_text(json.dumps(manifest,indent=2)+'\n')
with tarfile.open(out,'w:gz') as t:
    for f in files+[mp]:t.add(f,arcname=str(f.relative_to(p)),recursive=False)
print(json.dumps(dict(files=len(files),bytes=out.stat().st_size,sha256=hashlib.sha256(out.read_bytes()).hexdigest())))

"""Archive the completed experiment; execute remotely after all writers stop."""
import hashlib,json,socket,tarfile,time
from pathlib import Path
assert socket.gethostname()=='kexin-server'
r=Path(__file__).resolve().parent
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
manifest=r/'ARTIFACT_MANIFEST.json'
files=[];links=[]
for p in sorted(r.rglob('*')):
    if p==manifest:continue
    if p.is_symlink():links.append(dict(path=str(p.relative_to(r)),target=str(p.readlink())))
    elif p.is_file():files.append(dict(path=str(p.relative_to(r)),bytes=p.stat().st_size,sha256=digest(p)))
manifest.write_text(json.dumps(dict(created_wall_ns=time.time_ns(),files=files,symlinks=links,
    scope='Completed diagnostic source, results, logs, audits and retained failed attempts. Corpus/GPU index files outside this directory are referenced by manifests and are not bundled.'),indent=2))
out=r.parent/(r.name+'-evidence.tar.gz')
with tarfile.open(out,'w:gz',compresslevel=3) as t:t.add(r,arcname=r.name)
sha=digest(out)
Path(str(out)+'.sha256').write_text(sha+'  '+out.name+'\n')
print(json.dumps(dict(archive=str(out),bytes=out.stat().st_size,sha256=sha,files=len(files),symlinks=len(links))))

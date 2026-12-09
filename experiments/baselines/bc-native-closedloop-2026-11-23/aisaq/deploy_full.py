#!/usr/bin/env python3
"""Run under shared measurement.lock: preserve resident codecs, deploy full index."""
import hashlib,json,os,shutil,tarfile,time
from pathlib import Path
root=Path('/home/kec23008/bc-native-closedloop-20261123')
nvme=Path('/mnt/nvme-pg/gc-anns-kec23008/bc-native-closedloop-20261123')
log={'started_unix':time.time(),'steps':[]}
logpath=root/'aisaq/deploy-full-migration.json'
def save():logpath.write_text(json.dumps(log,indent=2)+'\n')
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
save()
source=nvme/'pipeann/codecs/rabitq8';target=root/'staging/resident-codecs/rabitq8'
assert source.is_dir() and not source.is_symlink() and not target.exists()
files=list(source.iterdir());assert len(files)==4 and all(f.is_file() for f in files)
target.parent.mkdir(parents=True,exist_ok=True)
shutil.copytree(source,target)
hashes={f.name:digest(f) for f in files}
assert all(digest(target/name)==h for name,h in hashes.items())
log['codec_hashes']=hashes;log['codec_source']=str(source);log['codec_preserved_copy']=str(target);save()
old=source.with_name('rabitq8.verified-migration-old');assert not old.exists()
source.rename(old);source.symlink_to(target,target_is_directory=True)
assert all(digest(source/name)==h for name,h in hashes.items())
shutil.rmtree(old)
log['steps'].append('Verified codec copy, replaced original directory by symlink, removed only duplicated experiment files');save()
expected={
 'sift_disk.index':(4096004096,'0d65f1a0a1c15dbb40a8474141eba37f341c1e3ae50776a523046af18031736b'),
 'sift_pq_compressed.bin':(32000008,'86ba1451ff3ac45d3840dcbef4d9334d21a804bcf47da9707d45d9ef2d47bd69'),
 'sift_pq_pivots.bin':(135836,'fad38b10632fbaa4597203e074744b308a9864bcd0e0f518e7a82885dc8a66a7')}
free=shutil.disk_usage(nvme).free
log['free_before_full_bytes']=free;save()
# statvfs available excludes reserved filesystem blocks, matching df Available.
v=os.statvfs(nvme);available=v.f_bavail*v.f_frsize
assert available-sum(x[0] for x in expected.values()) >=5*(1<<30)+1048576,(available,expected)
stage=nvme/'aisaq/.incoming-full-v1';dest=nvme/'aisaq/full'
assert not stage.exists() and not dest.exists();stage.mkdir()
archive=root/'aisaq/deployment-full.tar.gz'
assert digest(archive)=='178384ee68e25ff6f6be3b0f28e835897b0e5b2a2f52961215063495e1b79e60'
seen=[]
with tarfile.open(archive,'r:gz') as t:
 for member in t:
  assert member.isfile() and member.name.startswith('indexes/full/')
  name=member.name.removeprefix('indexes/full/')
  assert name in expected and name not in seen and member.size==expected[name][0]
  with t.extractfile(member) as fi,(stage/name).open('xb') as fo:
   shutil.copyfileobj(fi,fo,length=8<<20)
  assert digest(stage/name)==expected[name][1]
  seen.append(name)
assert set(seen)==set(expected)
stage.rename(dest)
v=os.statvfs(nvme);available=v.f_bavail*v.f_frsize
assert available>=5*(1<<30),available
log.update(full_files=expected,full_prefix=str(dest/'sift'),available_after_bytes=available,complete=True,finished_unix=time.time());save()
print(json.dumps(log,indent=2))

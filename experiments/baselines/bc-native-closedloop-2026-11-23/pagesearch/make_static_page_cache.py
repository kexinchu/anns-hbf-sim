#!/usr/bin/env python3
"""Freeze ordinary hot-page ranks by aggregating native training page anchors."""
import argparse,csv,fcntl,hashlib,json,struct,time
from pathlib import Path
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/home/kec23008/bc-native-closedloop-20261123'))
p.add_argument('--partition',type=Path,default=Path('/mnt/nvme-pg/gc-anns-kec23008/bc-native-closedloop-20261123/pagesearch/indexes/sift1m_partition.bin'))
p.add_argument('--training-artifact',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
assert not a.output.exists();a.output.mkdir(parents=True)
source=json.loads(a.training_artifact.read_text());assert source['selected_zero_count']==0
start=time.monotonic()
with (a.root/'measurement.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 with a.partition.open('rb') as f:
  capacity,npages,n=struct.unpack('<QQQ',f.read(24));assert (capacity,npages,n)==(5,200000,1000000)
  for _ in range(npages):
   size,=struct.unpack('<I',f.read(4));assert size==5;f.seek(size*4,1)
  mapping=struct.unpack('<'+'I'*n,f.read(n*4));assert max(mapping)<npages
 counts=[0]*npages
 freq=a.training_artifact.parent/'cache-training.csv'
 with freq.open() as f:
  for row in csv.DictReader(f):counts[mapping[int(row['node_id'])]]+=int(row['visits'])
 ranked=sorted(range(npages),key=lambda pid:(-counts[pid],pid))
 raw=struct.pack('<II',0x31504342,npages)+struct.pack('<'+'Q'*npages,*[(pid+1)*4096 for pid in ranked])
 (a.output/'page_offsets.bin').write_bytes(raw)
 doc=dict(format='BCP1 little-endian uint32 count, ranked uint64 byte offsets',method=source['method'],nav_percent=source['nav_percent'],mem_L=source['mem_L'],page_count=npages,
  positive_pages=sum(c>0 for c in counts),training_source=source,training_artifact_sha256=sha(a.training_artifact),frequency_csv_sha256=sha(freq),partition_sha256=sha(a.partition),
  page_offsets_sha256=hashlib.sha256(raw).hexdigest(),index_manifest_sha256=source['index_manifest_sha256'],aggregation_wall_seconds=time.monotonic()-start,
  scope='Static ordinary 4KiB cache ranking from training only. Actual frontier-node counts aggregate to requested-page frequencies on the same shuffled layout. No new training search and no test/profile query selection.')
 (a.output/'page_cache_artifact.json').write_text(json.dumps(doc,indent=2)+'\n')
print(json.dumps(doc,indent=2))

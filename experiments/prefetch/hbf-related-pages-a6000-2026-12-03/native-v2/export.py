import hashlib,json,tarfile
from pathlib import Path
p=Path(__file__).resolve().parent
names=[x for x in p.iterdir() if x.is_file() and x.name!="manifest.json" and (x.suffix in ['.py','.cu','.cuh','.cpp','.csv','.json','.jsonl','.log'] or x.name in ['native','native_wide','native_micro_final'])]
manifest={}
for f in names:
 h=hashlib.sha256()
 with f.open('rb') as inp:
  for block in iter(lambda:inp.read(4*1024*1024),b''):h.update(block)
 manifest[f.name]=dict(bytes=f.stat().st_size,sha256=h.hexdigest())
manifest['raw_trace_location']=str(p)
(p/'manifest.json').write_text(json.dumps(manifest,indent=2))
with tarfile.open(p/'artifacts.tar.gz','w:gz') as tar:
 for f in names+[p/'manifest.json']:
  if f.name not in ['runs.jsonl','wide_related_runs.jsonl'] and f.suffix not in ['.so'] and f.name not in ['native','native_wide','native_micro_final']:tar.add(f,arcname=f.name)
 # Keep earlier native timing summaries locally, full traces retained remotely.
 for name in ['summary.json','resident_summary.json','micro.csv','main.cu','kernels.cuh','full.log']:
  f=p/'serial_control_first'/name
  if f.exists():tar.add(f,arcname='serial_control_first/'+name)
print('archive', (p/'artifacts.tar.gz').stat().st_size)

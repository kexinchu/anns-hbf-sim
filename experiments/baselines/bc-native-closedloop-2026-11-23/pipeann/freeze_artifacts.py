#!/usr/bin/env python3
"""Stage immutable generated-index/runtime bundles; does not transfer data."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys,tarfile
p=Path(sys.argv[1]).resolve()
def sha(f):
 h=hashlib.sha256()
 with f.open('rb') as s:
  for b in iter(lambda:s.read(8<<20),b''):h.update(b)
 return h.hexdigest()
files=list((p/'indices').glob('sift1m_r64pq32_*'))
files=[f for f in files if '_SAMPLE_RATE_' not in f.name]
files+=list((p/'nav10').glob('sift1m_r64pq32_mem.index*'))
for codec in ['rabitq','rabitq4','rabitq8']:files+=list((p/'codecs'/codec).glob('sift1m_r64_*'))
files+=list((p/'variants').rglob('index*'))
files+=[p/'variants.json']
entries=[]
for f in sorted(files):
 entry={'path':str(f.relative_to(p))}
 if f.is_symlink():
  assert f.resolve().is_relative_to(p)
  entry['symlink']=os.readlink(f)
 else:entry.update(bytes=f.stat().st_size,sha256=sha(f))
 entries.append(entry)
manifest={'native_current_commit':'9fc73d09a1d6536ed4b6a58654c29225293b092d','files':entries,
 'total_regular_bytes':sum(x.get('bytes',0) for x in entries),
 'source':'Public SIFT1M base only; graph R64 L128, PQ32, native alternative RaBitQ codes; memory nav1%/10%. No private request trace is an index-build input.'}
(p/'INDEX_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
archive=p/'pipeann-index-bundle.tar'
assert not archive.exists()
with tarfile.open(archive,'w',dereference=False) as t:
 for f in sorted(files)+[p/'INDEX_MANIFEST.json']:t.add(f,arcname=str(f.relative_to(p)),recursive=False)
runtime=p/'runtime';runtime.mkdir(exist_ok=True);(runtime/'lib').mkdir(exist_ok=True)
for kind in ['timing','instrumented']:
 shutil.copy2(p/kind/'build-static/tests/search_disk_index',runtime/('search_disk_index_'+kind))
shutil.copy2(p/'run_case.py',runtime/'run_case.py')
ldd=subprocess.check_output(['ldd',str(runtime/'search_disk_index_timing')],text=True)
(runtime/'ldd.txt').write_text(ldd)
skip={'libc.so.6','libm.so.6','libpthread.so.0','libdl.so.2','librt.so.1'}
for line in ldd.splitlines():
 parts=line.split()
 if len(parts)>=3 and parts[1]=='=>' and parts[2].startswith('/') and parts[0] not in skip:
  shutil.copy2(parts[2],runtime/'lib'/parts[0])
rfiles=[f for f in runtime.rglob('*') if f.is_file()]
rm={'files':[{'path':str(f.relative_to(runtime)),'bytes':f.stat().st_size,'sha256':sha(f)} for f in sorted(rfiles)],
 'cpu_build':'Intel Xeon Gold6338 AVX512+VPOPCNTDQ','abi':'Ubuntu22.04 glibc2.35',
 'scope':'Native core timing versus diagnostic binary, identical resource/warmup/CPU-affinity driver controls.'}
(runtime/'RUNTIME_MANIFEST.json').write_text(json.dumps(rm,indent=2)+'\n')
with tarfile.open(p/'pipeann-runtime-bundle.tar.gz','w:gz') as t:t.add(runtime,arcname='.')
out={'index_bundle_bytes':archive.stat().st_size,'index_bundle_sha256':sha(archive),
 'runtime_bundle_sha256':sha(p/'pipeann-runtime-bundle.tar.gz'),'index_regular_bytes':manifest['total_regular_bytes']}
(p/'BUNDLE_MANIFEST.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))

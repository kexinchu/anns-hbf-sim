from pathlib import Path
import hashlib,json,subprocess,tarfile,os
P=Path('.');assert Path('CHECKED').exists();assert json.load(open('FINAL_ACCEPTANCE.json'))['status']=='PASS'
def sha(path,limit=None):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  while limit is None or limit>0:
   b=f.read(8*1024*1024 if limit is None else min(8*1024*1024,limit))
   if not b:break
   h.update(b)
   if limit is not None:limit-=len(b)
 return h.hexdigest()
inputs={}
for path,limit in [('queries.f32',None),('gt.u32',None),('/home/kec23008/hbf-blockgraph-2026-11-24/graph.u32',None),('/home/kec23008/hbf-blockgraph-2026-11-24/order.u32',None),('/home/kec23008/hbf-blockgraph-2026-11-24/inverse.u32',None),('/dev/shm/hbf_gemm25m_base.f32',10000000*200*4),('/dev/shm/hbf-batch8-v11-20261204/hbf_device.o',None),('/tmp/anns-cagra-closure-20261202/build/eventlab/libhbf_eventlab.a',None),('/tmp/anns-cagra-closure-20261202/build/libanns_hbm.a',None)]:
 f=Path(path);inputs[str(f.resolve())]={'sha256':sha(f,limit),'hashed_bytes':limit if limit is not None else f.stat().st_size,'mtime_ns':f.stat().st_mtime_ns}
Path('INPUT_MANIFEST.json').write_text(json.dumps(inputs,indent=2))
hardware=subprocess.check_output(['nvidia-smi','-i','GPU-474505f8-4b3d-0ba7-65de-8014425baee0','--query-gpu=uuid,name,driver_version,memory.total','--format=csv,noheader'],text=True)
Path('ENVIRONMENT.json').write_text(json.dumps({'gpu':hardware.strip(),'nvcc':subprocess.check_output(['/usr/local/cuda/bin/nvcc','--version'],text=True),'g++':subprocess.check_output(['g++','--version'],text=True),'note':'inventory captured after measurement; runtime contention checked by guard.jsonl'},indent=2))
files=[]
for f in P.rglob('*'):
 if not f.is_file() or f.is_symlink() or '__pycache__' in f.parts or f.name in ['collect.log','MANIFEST.json','results.tgz']:continue
 if f.suffix in ['.py','.cu','.cuh','.cpp','.h','.sh','.cfg','.md','.json','.jsonl','.log','.npz','.u32','.so'] or f.name in ['CHECKED','SMOKE_ACCEPTED','cosim_hbxim']:files.append(f)
manifest={str(f):{'bytes':f.stat().st_size,'sha256':sha(f)} for f in files};Path('MANIFEST.json').write_text(json.dumps(manifest,indent=2));files.append(Path('MANIFEST.json'))
archive=Path('/tmp/hbf-fused-top8-v23-results.tgz')
with tarfile.open(archive,'w:gz',compresslevel=1) as out:
 for f in sorted(files):out.add(f,arcname=str(f))
print(json.dumps({'archive':str(archive),'bytes':archive.stat().st_size,'sha256':sha(archive),'files':len(files)}),flush=True)

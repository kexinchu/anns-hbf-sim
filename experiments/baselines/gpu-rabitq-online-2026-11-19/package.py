from pathlib import Path
import subprocess,hashlib,json,tarfile,shutil,os,importlib.metadata as md
r=Path('/home/kexin/gpu-rabitq-online-20261119');d=Path('/data/gpu-rabitq-feedback-highdim')
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
shutil.copy('/home/kexin/gpu-rabitq-feedback-20261119/query_original.cu',r/'query_original.cu')
shutil.copy(d/'data_manifest.json',r/'gist_data_manifest.json')
manifest={'upstream_commit':subprocess.check_output(['git','-C','/home/kexin/GPU-CPU-ANNS/external/cuvs_rabitq','rev-parse','HEAD'],text=True).strip(),'original_checkout_status':subprocess.check_output(['git','-C','/home/kexin/GPU-CPU-ANNS/external/cuvs_rabitq','status','--porcelain'],text=True),'hardware':subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],text=True).strip(),'live_gpu_processes':subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader'],text=True).strip(),'libraries':{x:md.version(x) for x in ['libcuvs-cu12','librmm-cu12','libraft-cu12','cupy-cuda12x','numpy','h5py']},'files':{},'invalid_runs':['gist_calibrate_invalid_omp','gist_calibrate_invalid_overlap','gist_calibrate_invalid_omp_env','gist_matrix_calibrate_screen'],'timing':'full device-resident search API plus sync per batch; no load/build/H2D or validation; 448 evaluation queries; warmup then 7 repetitions; 3 processes'}
for p in list(r.glob('bench*'))+list(r.glob('query_*.cu'))+[r/'main.cpp',r/'index.bin',d/'index.bin',d/'gist.hdf5',d/'queries.f32',d/'truth.u32']:
 if p.is_file():manifest['files'][str(p)]={'bytes':p.stat().st_size,'sha256':sha(p)}
(r/'manifest.json').write_text(json.dumps(manifest,indent=2))
with tarfile.open(r/'evidence.tar.gz','w:gz') as tar:
 for p in sorted(r.rglob('*')):
  rel=p.relative_to(r)
  if p.is_symlink() or not p.is_file():continue
  if rel.parts[0]=='obj' and p.suffix not in ['.log','.cmd']:continue
  if p.name.startswith('bench') or p.name in ['evidence.tar.gz','index.bin']:continue
  tar.add(p,arcname=str(rel))
print('PACKAGED', (r/'evidence.tar.gz').stat().st_size,flush=True)

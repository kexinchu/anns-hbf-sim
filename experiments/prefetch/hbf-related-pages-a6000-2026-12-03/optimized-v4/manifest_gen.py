import hashlib,json,subprocess
from pathlib import Path
p=Path('.')
d={}
for name in ['runs.jsonl','traces.jsonl','run.cu','kernels.cuh','base_main.cu','analyze.py','hbf_model.cpp','report.py','guard.py','guard.jsonl','run.log','build.log','build_disk_full.log','first_pass/runs.jsonl','first_pass/traces.jsonl','first_pass/report.log']:
 f=p/name;h=hashlib.sha256()
 with f.open('rb') as src:
  for b in iter(lambda:src.read(1024*1024),b''):h.update(b)
 d[name]=dict(bytes=f.stat().st_size,sha256=h.hexdigest())
faiss=Path('/home/kec23008/hbf-official-topk-2026-11-20/faiss-src')
meta=dict(files=d,faiss_commit=subprocess.check_output(['git','-C',str(faiss),'rev-parse','HEAD'],text=True).strip(),faiss_select_sha256=hashlib.sha256((faiss/'faiss/gpu/utils/Select.cuh').read_bytes()).hexdigest(),gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,uuid,driver_version','--format=csv'],text=True),nvcc=subprocess.check_output(['/usr/local/cuda/bin/nvcc','--version'],text=True),compile_flags='-O3 -std=c++17 -arch=sm_86 --fmad=false')
(p/'remote_manifest.json').write_text(json.dumps(meta,indent=2))

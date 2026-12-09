import sys,json,hashlib,subprocess,platform
import numpy,faiss
from runner import P
files={}
for pat in ('*.py','*.cpp','*.sh','*.so','PROTOCOL.md'):
 for p in P.glob(pat):files[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
out=dict(host=platform.node(),python=sys.version,numpy=numpy.__version__,faiss=faiss.__version__,compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.total,memory.used,utilization.gpu','--format=csv,noheader'],text=True),files_sha256=files,search_threads=8,search_nice=10,gt_physical_gpu=1,unrelated_jobs_stopped=False)
(P/'environment.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))

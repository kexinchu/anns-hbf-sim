import json,hashlib,tarfile,subprocess
from pathlib import Path
P=Path(__file__).resolve().parent
(P/'hardware.txt').write_text(subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version,memory.total','--format=csv'],text=True)+subprocess.check_output(['/usr/local/cuda/bin/nvcc','--version'],text=True))
files=[p for p in P.rglob('*') if p.is_file() and not any(x in p.parts for x in ['compiler-tmp','__pycache__']) and p.name not in ['raw_evidence.tgz','SHA256.json']]
manifest={str(p.relative_to(P)):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in files}
(P/'SHA256.json').write_text(json.dumps(manifest,indent=2))
with tarfile.open(P/'raw_evidence.tgz','w:gz',compresslevel=3) as tar:
 for p in files+[P/'SHA256.json']:tar.add(p,arcname=str(p.relative_to(P)))
print('ARCHIVED',len(files),(P/'raw_evidence.tgz').stat().st_size)

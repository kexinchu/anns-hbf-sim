import socket,json,hashlib,subprocess
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
P=Path(__file__).resolve().parent
z={'host':socket.gethostname(),'gpu':subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version','--format=csv,noheader'],text=True),'files':{}}
for n in ['graph.u32','controller.so','gemm.so','gemm_tensor.so','native_mips16.idx']:
 f=P/n;z['files'][n]={'bytes':f.stat().st_size,'sha256':hashlib.file_digest(f.open('rb'),'sha256').hexdigest()}
f=open('/dev/shm/hbf_gemm25m_base.f32','rb');h=hashlib.sha256();left=10000000*200*4
while left:
 b=f.read(min(left,64*1024**2));assert b;h.update(b);left-=len(b)
z['base_prefix']={'file':'/dev/shm/hbf_gemm25m_base.f32','offset':0,'bytes':10000000*200*4,'sha256':h.hexdigest()}
(P/'provenance.json').write_text(json.dumps(z,indent=2));print('PROVENANCE COMPLETE')

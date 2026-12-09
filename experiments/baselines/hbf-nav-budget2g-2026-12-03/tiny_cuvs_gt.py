import os,socket,json,struct,faulthandler
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys01'
os.environ['NVIDIA_TF32_OVERRIDE']='0'
faulthandler.enable();faulthandler.dump_traceback_later(60,repeat=True)
import numpy as np
from prepare_gt32m_cuvs import guard
guard(0)
print('before_backend_import',flush=True)
import gt_cuvs_backend as b
P=Path('/dev/shm/hbf-nav-budget2g-kec23008-20261203');m=json.loads((P/'dataset32m_manifest.json').read_text())
assert m['complete'] and m['rows']==32000000
base=np.memmap(m['base_path'],mode='r',offset=8,dtype='<f4',shape=(32000000,512))
query=np.memmap(m['query_path'],mode='r',offset=8,dtype='<f4',shape=(10000,512))
print('before_tiny',flush=True);result=b.tiny(base,query,0)
(P/'gt32m_cuvs_tiny.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
faulthandler.cancel_dump_traceback_later()

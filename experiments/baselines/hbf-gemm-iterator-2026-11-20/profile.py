import os
from pathlib import Path
exec(Path('/home/kec23008/hbf-gemm-iterator-2026-11-20/experiment.py').read_text().rsplit("\nif __name__=='__main__':",1)[0])
family=os.environ.get('FAMILY','baseline')
if family!='baseline':
 basecl=bind(DEST/('lib'+family+'.so'));basecl.set_carveout.argtypes=[C.c_int];basecl.set_carveout(50)
for _ in range(2):
 ans,r=measure(-1,0)
 assert r['set_agreement']==1.0
print('COMPLETE',flush=True)

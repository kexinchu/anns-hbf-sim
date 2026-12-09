import os
from pathlib import Path
exec(Path('/home/kec23008/hbf-gemm-layout-2026-11-20/experiment.py').read_text().rsplit("\nif __name__=='__main__':",1)[0])
family=os.environ.get('FAMILY','relaxed');v=int(os.environ.get('VARIANT','5'))
if family.startswith('unroll'):
 basecl=bind(DEST/('lib'+family+'.so'));basecl.set_carveout.argtypes=[C.c_int];basecl.set_carveout(50);v=-1
else:custom=bind(DEST/('lib'+family+'.so'))
for _ in range(2):ans,r=measure(v,0)
print('COMPLETE',flush=True)

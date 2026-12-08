import os,sys
from pathlib import Path
root=Path('/dev/shm/kec23008-anns-distance-shapes-20261119')
for key,sub in [('TMPDIR','tmp'),('CUPY_CACHE_DIR','cupy-cache'),('CUDA_CACHE_PATH','cuda-cache'),('XDG_CACHE_HOME','xdg-cache')]:os.environ[key]=str(root/'t2i'/sub)
assert os.environ['CUDA_VISIBLE_DEVICES']=='1'
import cupy as cp
from activity import Activity
x=cp.arange(1024,dtype=cp.float32);y=x*2;cp.cuda.runtime.deviceSynchronize()
a=Activity(root/'activity'/'smoke.jsonl');a.start()
try:
 a.mark('smoke_begin');y=x*3;host=y.get();cp.cuda.runtime.deviceSynchronize();a.mark('smoke_end')
finally:
 cp.cuda.runtime.deviceSynchronize();a.stop()
assert host[-1]==3069
print('SMOKE_COMPLETE',flush=True)

import os,time,subprocess
from pathlib import Path
r=Path('/home/kexin/gpu-rabitq-online-20261119');d=Path('/data/gpu-rabitq-feedback-highdim')
while not (d/'gist.hdf5').exists() or (d/'gist.hdf5').stat().st_size!=3844648288:time.sleep(2)
if not (d/'base.f32').exists():subprocess.run(['/home/kexin/GPU-CPU-ANNS/.venv/bin/python',str(r/'prepare_gist.py')],check=True)
env=os.environ.copy();env.update(POOL='1',DEVICE_CACHE='1',HIGH_DIM='1')
env['LD_LIBRARY_PATH']=':'.join(str(p) for p in Path('/home/kexin/GPU-CPU-ANNS/.venv/lib/python3.12/site-packages/nvidia').glob('*/lib'))
subprocess.run([str(r/'bench_builder'),'32','128','1'],cwd=d,env=env,check=True)
print('INDEX_READY',flush=True)

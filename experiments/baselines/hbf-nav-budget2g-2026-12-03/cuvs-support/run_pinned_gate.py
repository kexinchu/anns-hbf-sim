import os,socket,subprocess,time,threading,json
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys01'
root=Path('/dev/shm/hbf-nav-budget2g-kec23008-20261203')
out=Path('/home/kec23008/hbf-nav-budget2g-2026-12-03/ivfpq32m/pinned-gate-001');out.mkdir(exist_ok=False)
uuid=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
def guard():
 rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True).splitlines()
 assert not [x for x in rows if x.split(',')[0].strip()==uuid and int(x.split(',')[1])!=os.getpid()]
for _ in range(30):guard();time.sleep(2)
os.environ['CUDA_VISIBLE_DEVICES']='0'
def watch():
 while True:
  time.sleep(2)
  try:guard()
  except Exception:(out/'interrupted.json').write_text('{}');os._exit(72)
threading.Thread(target=watch,daemon=True).start()
import rmm,cupy as cp
from rmm.allocators.cupy import rmm_cupy_allocator
mr=rmm.mr.StatisticsResourceAdaptor(rmm.mr.LimitingResourceAdaptor(rmm.mr.CudaMemoryResource(),2<<30))
rmm.mr.set_current_device_resource(mr);cp.cuda.set_allocator(rmm_cupy_allocator)
from pinned_refine_gate import run_gate
try:
 result=run_gate(root/'laion32m.fbin','/home/kec23008/docker-sys/OOD-ANNS/data/LAION10M/query.10k.fbin',Path(__file__).with_name('ivfpq32m-frozen-004.py'))
 counts=mr.allocation_counts;result['memory']=dict(current=int(counts.current_bytes),peak=int(counts.peak_bytes));(out/'result.json').write_text(json.dumps(result,indent=2))
except Exception as e:(out/'failure.json').write_text(json.dumps({'error':repr(e)}));raise

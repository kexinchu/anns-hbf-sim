import os
from pathlib import Path
os.chdir('/home/kec23008/hbf-cutlass-2026-11-19')
exec(Path('bench_final.py').read_text().split('bestbn=json.load')[0])
run_cut(1,False)
rows=[]
rt=C.CDLL('libcudart.so.12');assert rt.cudaProfilerStart()==0
cp.cuda.nvtx.RangePush('anns')
for i in range(3):
 ans,r=run_cut(1,False);rows.append(r)
cp.cuda.nvtx.RangePop()
assert rt.cudaProfilerStop()==0
Path('/home/kec23008/hbf-persistent-2026-11-19/traced_endpoint.json').write_text(json.dumps(rows,indent=2))

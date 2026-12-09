# Instrument only the largest padded-work bucket; do not extrapolate it to the whole pipeline.
from pathlib import Path
s=Path('run.py').read_text().split('# Warm compilation')[0]
s=s.replace('for b in np.flatnonzero(hc):','heavy=int(np.argmax(hc*ms*ns))\n  for b in np.flatnonzero(hc):')
s=s.replace('m,n,g=int(ms[b]),int(ns[b]),int(hc[b]);','if b==heavy:cp.cuda.nvtx.RangePush("heavy_gemm")\n   m,n,g=int(ms[b]),int(ns[b]),int(hc[b]);')
s=s.replace('if status:raise RuntimeError(status)','if b==heavy:cp.cuda.nvtx.RangePop()\n   if status:raise RuntimeError(status)')
exec(s)
run(q,'cublas');print('profile complete',flush=True)

import os,json,shutil
from pathlib import Path
ROOT=Path('/home/kec23008/hbf-gemm-issue-2026-11-20');p=ROOT/'profile';old=Path('/home/kec23008/hbf-retrieval-profile-2026-11-20')
shutil.copyfile(old/'export_trace.py',p/'export_trace.py')
t=(old/'viewer_template.html').read_text().replace('A6000 Retrieval Profile','A6000 GEMM Cache Optimization').replace('CUTLASS FP32 + 独立 top-10','CUTLASS FP32 / carveout50 + 寄存器缓存精确 top-10')
(p/'viewer_template.html').write_text(t)
d=json.loads((p/'measurements.json').read_text());d['source_kernel']='cache.cu cfg1 carveout50 + unchanged selection_scalar.cu cached_select<0>'
(p/'winner_provenance.json').write_text(json.dumps(d,indent=2))
os.chdir(p);exec((p/'export_trace.py').read_text())

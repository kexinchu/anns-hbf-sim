from pathlib import Path
import json,os,shutil
ROOT=Path('/home/kec23008/hbf-shape-topk-2026-11-20');P=ROOT/'profile';old=Path('/home/kec23008/hbf-retrieval-profile-2026-11-20')
shutil.copyfile(old/'export_trace.py',P/'export_trace.py')
t=(old/'viewer_template.html').read_text().replace('A6000 Retrieval Profile','A6000 Optimized Retrieval Profile').replace('CUTLASS FP32 + 独立 top-10','CUTLASS FP32 + 寄存器缓存精确 top-10')
(P/'viewer_template.html').write_text(t)
d=json.loads((P/'measurements.json').read_text());d['source_kernel']='Unchanged cutlass_occupancy.cu cfg1 materialized + selection_scalar.cu cached_select<0>'
# nsys runs as root, so preserve original and publish corrected provenance separately.
(P/'winner_provenance.json').write_text(json.dumps(d,indent=2))
os.chdir(P);exec((P/'export_trace.py').read_text())

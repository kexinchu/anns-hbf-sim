"""Metadata-only selector development freeze, no GPU imports or query reads."""
import hashlib,json,os,socket
from pathlib import Path
assert socket.gethostname()=='kexin-server'
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');O=R/'resident6'
P=Path('/home/kexin/GPU-CPU-ANNS/.venv/lib/python3.12/site-packages')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  while b:=f.read(8*1024**2):h.update(b)
 return h.hexdigest()
old=O/'partial_adc64_root_freeze_v1.json'
assert sha(old)=='08a3f510f5e79019ac2ba208ef90a254afae86e982d1ac6104c744027351150c'
f=json.loads(old.read_text())
source=['selector_dev_screen_v2.py','run_selector_dev_screen_v2.py','selector_standard_primitives.py',
 'strong_selector_candidates_v2.py','selector_air_bridge.cpp','selector_air_bridge_v2.so','build_selector_air_bridge_v2.sh']
libs=['nvidia/cuda_runtime/lib/libcudart.so.12','nvidia/cuda_nvrtc/lib/libnvrtc.so.12','rapids_logger/lib64/librapids_logger.so',
 'librmm/lib64/librmm.so','libcuvs/lib64/libcuvs.so']
F=dict(authorized=False,old_freeze_sha256=sha(old),source_sha256={n:sha(R/n) for n in source},
 library_sha256={str(P/n):sha(P/n) for n in libs},methods=['old','standard','air0','air1','air2','air3'],
 widths=[10,20000,50000,100000],query_ids=f['cpu_reference_query_ids'],
 limits=dict(wall_seconds=600,host_rss_bytes=12*1024**3,output_bytes=256*1024**2),
 bare_control=dict(widths=[20000,50000,100000],passes=3,selection_semantics='arbitrary_boundary_ties',
  qualification='actual raw quality required before main policy choice'),
 common_selector_cap_bytes=1024**3,rmm_cap_bytes=512*1024**2,
 selection_rule=dict(main='min mean of 24 query/R median wall_ms, R20k/50k/100k only',
  feature='min mean of eight query median bare10 wall_ms',tie='lexicographic method name'),
 scope='Development-only eight prior N-quantile queries, no heldout. No global-strongest claim.')
out=O/'selector_dev_draft_freeze_v3.json';assert not out.exists()
with out.open('x') as g:json.dump(F,g,indent=2);g.flush();os.fsync(g.fileno())
print(json.dumps(dict(path=str(out),sha256=sha(out),sources=F['source_sha256'])))

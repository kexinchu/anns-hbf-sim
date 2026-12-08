"""Metadata-only draft. No raw reads, construction or GPU context."""
from pathlib import Path
import json,hashlib,socket
assert socket.gethostname()=='kexin-server'
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');O=R/'resident6';B=Path('/data/bigann1b-gate')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
inputs=[O/'geometry_native1917_preflight.json',O/'training1917_membership_v1/manifest.json',O/'native_training1917_v1/complete.json',O/'native_training1917_v1/independent_artifact_audit.json',R/'geometry_1b_q1793.py',O/'geometry_qualified16/cache_manifest.json',B/'imi-layout.npz',O/'validation2000_routes.npz']
F=dict(authorized_construction=False,wall_seconds=21600,source_sha256={n:sha(R/n) for n in ['build_geometry_native1917.py','run_geometry_construction.py']},input_sha256={str(p):sha(p) for p in inputs},independent_audit_sha256=sha(O/'native_training1917_v1/independent_artifact_audit.json'),limits=dict(cpu_threads=1,address_space_bytes=16*1024**3,rss_bytes=16*1024**3,artifact_bytes=32*1024**3),scope='Construction A only; frozen complete-cell geometry and packed offline inverse; no query/raw quality/code scoring/bank fitting. No GPU or online map assumption.')
p=O/'geometry_native1917_construction_draft_freeze_v2.json';assert not p.exists();p.write_text(json.dumps(F,indent=2));print(json.dumps(dict(path=str(p),sha256=sha(p),sources=F['source_sha256'],authorized=False),indent=2))

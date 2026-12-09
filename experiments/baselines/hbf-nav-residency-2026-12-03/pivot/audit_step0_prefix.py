"""Remote-only CPU audit of normalized training sources and old probe prefix."""
import hashlib,json,socket
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02','REMOTE ONLY'
import numpy as np
root=Path(__file__).resolve().parents[1]
old=root/'rankings_INVALID_SOURCE_STEP0';new=root/'rankings'
M=342486
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
a=np.fromfile(old/'frequency_onehop.u32',dtype='<u4')[:M]
b=np.fromfile(new/'frequency_onehop.u32',dtype='<u4')[:M]
assert len(a)==len(b)==M
meta=json.loads((new/'manifest.json').read_text())
z=np.load(new/'train_paths.npz');starts=np.r_[0,np.cumsum(z['lengths'])[:-1]]
assert np.all(z['ids'][starts]==meta['training_entry_node'])
out=dict(page_count=M,entry=meta['training_entry_node'],all_paths_normalized=True,
    prefix_same_order=bool(np.array_equal(a,b)),prefix_same_membership=bool(np.array_equal(np.sort(a),np.sort(b))),
    new_prefix_only=int(len(np.setdiff1d(b,a))),old_prefix_sha256=hashlib.sha256(a.tobytes()).hexdigest(),
    new_prefix_sha256=hashlib.sha256(b.tobytes()).hexdigest(),
    old_full_rank_sha256=sha(old/'frequency_onehop.u32'),new_full_rank_sha256=sha(new/'frequency_onehop.u32'),
    train_paths_sha256=sha(new/'train_paths.npz'),source_manifest_sha256=sha(new/'manifest.json'),
    strong_hot_sha256=sha(new/'frequency_tie_onehop.u32'),
    note='Page count remains a capacity value only; changed membership requires native recalibration and cannot inherit old performance.')
(root/'pivot'/'step0_prefix_audit.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))

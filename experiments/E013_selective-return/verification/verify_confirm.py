"""T029 addendum. Reuse the original independent audits against a separate run."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import numpy as np
from check import examine, D, V

RUN="confirm-001"
OUT=V/RUN
OUT.mkdir(exist_ok=True)
if any(OUT.iterdir()):
    raise SystemExit("Use an empty confirmation verification directory to preserve existing results")
before=json.loads((D/"results/paired-001/run.json").read_text())
now=json.loads((D/"results"/RUN/"run.json").read_text())
assert now["command"]=="bash experiments/E013_selective-return/code/reserve.sh confirm-001"
assert now["working_directory"]==str(Path.cwd())
assert before["source_versions"]==now["source_versions"]
assert before["dataset"]==now["dataset"] and before["config_paths"]==now["config_paths"]
assert before["finished_at"]<now["started_at"]<now["finished_at"]
summary,d,wait,capacity=examine(RUN,256)
np.savez(OUT/"verified.npz",**d,wait=wait,capacity=capacity)
print(summary,flush=True)
original=dict(np.load(V/"verified.npz"))
for k in ("trace_index","repeat","query_offset","arm","order","epoch","hits","route_ms",
          "pages","commands","distinct_ids","chunks"):
    np.testing.assert_array_equal(d[k],original[k])
np.testing.assert_array_equal(capacity,original["capacity"])
np.testing.assert_array_equal(wait[:,:,0],original["wait"][:,:,0])
# Give the two prior scripts a disposable root resolving only their fixed input paths.
# This leaves paired-001 files and both scripts untouched.
with tempfile.TemporaryDirectory(dir=V) as tmp:
    root=Path(tmp)
    local=root/V
    local.mkdir(parents=True)
    for path in (Path("build/laion-ivf/scale/data/30m.gt.npy"),Path("build/tier30/spann/staged/p35.npz"),
                 Path("experiments/E011_gpu-delivery/results/paired-001")):
        (root/path).parent.mkdir(parents=True,exist_ok=True)
        (root/path).symlink_to(path.resolve())
    (root/D/"analysis").symlink_to((D/"analysis"/RUN).resolve())
    (local/"verified.npz").symlink_to((OUT/"verified.npz").resolve())
    (local/"references.npz").symlink_to((V/"references.npz").resolve())
    for script in ["metrics.py","robustness.py"]:
        subprocess.run([sys.executable,"-B",str((V/script).resolve())],cwd=root,check=True)
    for file in ("recomputed.json","robustness.json"):
        shutil.copyfile(local/file,OUT/file)

def total(x,w):
    return sum(x[k] for k in ("route_ms","map_ms","sq_ms","cq_ms","score_ms"))+w[:,:,1,-1]
paired=total(original,original["wait"])
confirmed=total(d,wait)
def measurements(t):
    return dict(qps=(4000/t.mean(axis=0)).tolist(),p99=np.quantile(t,.99,axis=0).tolist(),
                margin_to_full_us=(t[:,0]-t[:,2]).mean()*1000,
                saving_against_whole_single_us=(t[:,1]-t[:,2]).mean()*1000,
                margin_to_full_ratio=t[:,0].sum()/t[:,2].sum())
summary["initial"]=measurements(paired)
summary["confirmation"]=measurements(confirmed)
summary["confirm_minus_paired_us"]=((confirmed-paired).mean(0)*1000).tolist()
summary["margin_change_us"]=summary["confirmation"]["margin_to_full_us"]-summary["initial"]["margin_to_full_us"]
summary["difference_of_batch_p99_ms_vs_full_single"]=[float(np.quantile(confirmed[:,2],.99)-np.quantile(confirmed[:,i],.99)) for i in (0,1)]
summary["paired_source_and_inputs_same"]=True
summary["analysis_hashes"]={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
    [D/"analysis/summarize.py",*(D/"analysis"/RUN/f for f in ("service.csv","components.csv","stages.npz"))]}
(OUT/"evidence.json").write_text(json.dumps(summary,indent=2)+"\n")
print(summary)

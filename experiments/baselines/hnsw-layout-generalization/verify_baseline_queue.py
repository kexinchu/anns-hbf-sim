"""Verify full Porder permutation equivalence after replacing its linear queue."""
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np

root = Path(__file__).resolve().parent
rng = np.random.default_rng(2)
results=[]
with tempfile.TemporaryDirectory() as name:
    work=Path(name)
    for n in (10,100,1000):
        graph=np.array([rng.choice(n,min(n,10),replace=False) for _ in range(n)],dtype=np.int32)
        weights=rng.integers(1,15,size=graph.shape).astype(np.float32)
        with (work/'graph').open('wb') as handle:
            np.asarray(graph.shape,dtype=np.uint64).tofile(handle)
            graph.tofile(handle)
        weights.tofile(work/'weights')
        for mode in ('porder','porder_fast'):
            subprocess.run([str(root/'baselines_fast_native'),str(work/'graph'),mode,
                            str(work/mode),str(work/'weights'),'5'],check=True)
        assert (work/'porder').read_bytes()==(work/'porder_fast').read_bytes()
        results.append({'nodes':n,'full_permutation_equal':True})
(root/'baseline_queue_verification.json').write_text(json.dumps(results,indent=2))
print(results)

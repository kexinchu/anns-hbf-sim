"""T205. Verify the five supplementary SPANN r0 routes with archived GPU answers."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

dst = Path(sys.argv[1])
e46 = Path('experiments/E046_motivation-sg3/results')
e55 = Path('experiments/E055_recall-h200/results')
scored = e46/'actual-001/raw'
trace = e46/'spann-supp-001/raw/traces'
export = e55/'lists-002/raw'
budgets = (15, 19, 20, 27, 68)
sources = {}


def checked(path, manifest):
    with path.open('rb') as f:
        h = hashlib.file_digest(f,'sha256').hexdigest()
    assert h == manifest[str(path)], path
    sources[str(path)] = h
    return path


def digest(a):
    return hashlib.sha256(a.tobytes(order='C')).hexdigest()


def hashes(root):
    record = json.loads((root/'run.json').read_text())
    assert record['status'] == 'completed'
    return record['raw_sha256']


actual = hashes(scored.parent)
route = hashes(trace.parents[1])
output = hashes(export.parent)
route_sha = json.loads(checked(scored/'info.json',actual).read_text())['source']
inputs = json.loads(checked(export/'inputs.json',output).read_text())
gt = np.load(checked(Path('build/laion-ivf/scale/data/30m.gt.npy'),inputs))[256:1280]
query = np.load(checked(Path('build/laion-ivf/graph-v1/query.npy'),inputs))[:1024]
assert digest(gt) == 'e5892f7430bd2faeb52c1b38b36b6899739d012e6964efd9117001b354c0ca16'
assert digest(query) == 'cbd05e552a87abbca24c724a1acb84d5595d83b5c4afca688c648d967779f05b'
stems = {p:f'spann_p{p:03d}_r0' for p in budgets}
parts = {p:[] for p in budgets}
for b in range(256):
    with np.load(checked(scored/f'b{b:03d}.npz',actual)) as data:
        for p, stem in stems.items():
            ans = data[stem+'_answer']
            assert ans.shape == (4,10) and np.issubdtype(ans.dtype,np.integer)
            parts[p].append(ans)

summary = []
arrays = {}
for p, stem in stems.items():
    a = np.concatenate(parts[p])
    assert a.shape == gt.shape == (1024,10)
    assert a.min() >= 0 and a.max() < 30_000_000
    assert np.all(np.diff(np.sort(a.astype('i8'),axis=1),axis=1)>0)
    hits = (a[:,:,None] == gt[:,None,:]).any(axis=1)
    counts = hits.sum(axis=1,dtype='i8')
    src = checked(trace/(stem+'.npz'),route)
    assert sources[str(src)] == route_sha[stem] == inputs[str(src)]
    with np.load(src) as z, np.load(checked(export/f'spann_p{p}.npz',output)) as t:
        assert str(t['evidence_path']) == str(src)
        assert str(t['quality_source']) == 'gt_membership'
        np.testing.assert_array_equal(z['gt_hits'],hits)
        np.testing.assert_array_equal(t['hits_q'],counts)
        assert hits.mean() == z['recall'] == t['recall']
    arrays[stem+'_answers'] = a
    arrays[stem+'_hits_q'] = counts
    summary.append(dict(p=p,hits=int(counts.sum()),recall=float(hits.mean()),
                        ordered_answers_sha256=digest(a),hits_q_sha256=digest(counts),
                        dtype=a.dtype.str,hits_dtype=counts.dtype.str))
    print(stem, counts.sum(), hits.mean(), digest(a), digest(counts), flush=True)
with (dst/'verified_answers.npz').open('xb') as f:
    np.savez(f,**arrays)
(dst/'verification.json').write_text(json.dumps(summary,indent=2)+'\n')
(dst/'inputs.json').write_text(json.dumps(sources,indent=2)+'\n')

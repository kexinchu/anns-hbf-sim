"""CPU-only direct FP64 result audit, independent of graph engine and Assets."""
import argparse,json,hashlib,struct
from pathlib import Path
import numpy as np

def fbin(path):
    with path.open('rb') as f:n,d=struct.unpack('<II',f.read(8))
    assert path.stat().st_size==8+4*n*d
    return np.memmap(path,mode='r',dtype='<f4',offset=8,shape=(n,d))

def main():
    p=argparse.ArgumentParser();p.add_argument('suite',type=Path);p.add_argument('--data',type=Path,default=Path('/home/kec23008/ANNS-Data/LAION10M'));a=p.parse_args()
    base=fbin(a.data/'base.10M.fbin');queries=fbin(a.data/'query.10k.fbin');results=[]
    for f in sorted(a.suite.glob('*/summary.json')):
        s=json.loads(f.read_text());cfg=s['config'];ids=np.load(f.parent/'answers.npy');dd=np.load(f.parent/'distances.npy')
        assert ids.shape==(cfg['count'],10) and dd.shape==ids.shape
        assert np.isfinite(dd).all() and np.all(ids>=0) and np.all(ids<len(base))
        assert all(len(set(row))==10 for row in ids)
        q=np.asarray(queries[cfg['offset']:cfg['offset']+len(ids)],dtype=np.float64)
        reference=np.sum((np.asarray(base[ids],dtype=np.float64)-q[:,None,:])**2,axis=2)
        assert np.allclose(dd,reference,atol=3e-6,rtol=3e-6),f.parent
        results.append(dict(run=f.parent.name,queries=len(ids),direct_FP64_distances_pass=True,
            max_absolute_error=float(np.max(np.abs(dd-reference))),
            answers_sha256=hashlib.sha256((f.parent/'answers.npy').read_bytes()).hexdigest(),
            distances_sha256=hashlib.sha256((f.parent/'distances.npy').read_bytes()).hexdigest()))
    out=dict(runs=results,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='CPU direct FP64 L2 of returned original FP32 vectors; checks final distances/IDs, not complete candidate-generation optimality')
    (a.suite/'direct-FP64-output-audit.json').write_text(json.dumps(out,indent=2));print(json.dumps(dict(runs=len(results),maximum_error=max(r['max_absolute_error'] for r in results))))

if __name__=='__main__':main()

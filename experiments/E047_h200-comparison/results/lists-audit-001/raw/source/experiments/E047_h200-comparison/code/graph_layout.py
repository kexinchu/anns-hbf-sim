"""Physical pages for partial batches, reconstructed independent of calibration."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from graph_trace import FROZEN, field, DATA, N, windows, recall, sha
from graph_extra import GRID

def main(raw):
    gt=np.load(DATA/'scale/data/30m.gt.npy',mmap_mode='r')[256:1280]
    frozen,ids,_=windows(FROZEN,4)
    truth=recall(ids,gt)
    assert truth==0.95087890625
    paths=[field(FROZEN,s) for s in ('ids','spans','cuts')]
    (raw/'inputs.json').write_text(json.dumps(dict(sha256={str(p):sha(p) for p in paths},
        gt=hashlib.sha256(gt.tobytes()).hexdigest()),indent=2)+'\n')
    out=raw/'layout'
    out.mkdir()
    for b in GRID:
        pages=[]; cuts=[0]; batches=[]; useful=[]; sizes=[]
        for i,start in enumerate(range(0,N,b)):
            seen=set()
            ids=set()
            group=frozen[start:start+b]
            sizes.append(len(group))
            for wave in group.T:
                live=wave[wave>=0].tolist()
                ids.update(live)
                reads=sorted(set(k//3 for k in live)-seen)
                if reads:
                    pages.extend(reads)
                    cuts.append(len(pages))
                    batches.append(i)
                    seen.update(reads)
            useful.append(len(ids)*1024)
        assert sum(sizes)==N and sizes[-1]==N%b
        with (out/f'bang_b{b}.npz').open('xb') as f:
            np.savez(f,method='bang',B=b,recall=truth,pages=np.asarray(pages,'<u4'),
                     cuts=np.asarray(cuts,'<i8'),batch=np.asarray(batches,'<i4'),useful_bytes=np.asarray(useful,'<i8'))
        print(b,sizes,len(pages),len(batches),sum(useful),flush=True)

if __name__=='__main__':
    main(Path(sys.argv[1]))

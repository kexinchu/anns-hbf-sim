"""Tune the rolling direct-I/O depth on calibration queries only."""
import json
import sys
import numpy as np
from reader import DirectReader, check, OUT, DISK, TRACE, PAGE, P


def tune(n):
    tag = f'{n}m.p{P[n]}'
    if n == 30:
        raw = np.load(TRACE / f'{tag}.k512.final.npz')['ids'][:256]
        short = np.load(TRACE / f'{tag}.k512.short.npy')[:256]
    else:
        raw = np.load(TRACE / f'{tag}.shared.npz')['ids'][:256]
    groups = [('raw', raw, 4, 0, f'{n}m.f16')]
    if n == 30:
        groups.append(('code', short, 8, 6_500_000, '30m.refine.pages'))
    selected = {}
    runs = []
    for kind, ids, per_page, min_id, file in groups:
        reader = DirectReader(DISK / file, 32)
        pages = [np.unique(row[row >= min_id]//per_page).astype('i4') for row in ids]
        buf = np.empty((max(map(len,pages))+1)*PAGE,'u1')
        aligned = buf.ctypes.data + (-buf.ctypes.data)%PAGE
        # All depths see identical calibration IDs and query order in each pass.
        rng = np.random.default_rng(912)
        for rep in range(2):
            order = rng.choice(256,64,replace=False)
            for depth in rng.permutation([16,32,64,128,256,512]):
                reader.depth(int(depth))
                before = reader.counters()
                for i in order:
                    page = pages[i]
                    check(reader.disk_read(page.ctypes.data,len(page),aligned))
                after = reader.counters()
                runs.append(dict(kind=kind,rep=rep,depth=int(depth),
                                 GBps=(after[0]-before[0])/(after[1]-before[1])))
        eligible = [r for r in runs if r['kind']==kind]
        selected[kind] = max(set(r['depth'] for r in eligible),
                             key=lambda d: np.mean([r['GBps'] for r in eligible if r['depth']==d]))
        reader.close()
    (OUT / f'{n}m.tune.json').write_text(json.dumps(dict(selected=selected,runs=runs),indent=2))
    print(n,selected,flush=True)


if __name__=='__main__':
    for n in map(int,sys.argv[1:]):
        tune(n)

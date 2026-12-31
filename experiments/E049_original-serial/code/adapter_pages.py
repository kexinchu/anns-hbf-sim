"""Post-hoc page counts on the frozen E049 winners. No timing model changes."""
import csv
import sys
from pathlib import Path
import numpy as np

A = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(A.parent/'E047_h200-comparison/code'))
from graph_trace import FROZEN, windows
from list_layout import get

def count_distinct(keys, batch):
    return sum(np.unique(keys[i:i+batch][keys[i:i+batch]>=0]).size
               for i in range(0, len(keys), batch))

def counts(r):
    m, b = r['method'], int(r['B'])
    if m in ('rummy', 'spann'):
        heads, active, _, _, sizes, _, _ = get(m)
        pages = heads.copy().astype('i8')
        pages[~active] = -1
        def count(batch):
            h = (np.unique(pages[i:i+batch]) for i in range(0, len(pages), batch))
            return sum(int(sizes[z[z>=0]].sum()) for z in h)
        scope = 'lists'
    else:
        if m == 'bang':
            keys = windows(FROZEN, 4)[0] // 3
            scope = 'graph records'
        else:
            width = 32 if m == 'fusion' else 256
            with np.load(f'build/tier-frontier/ivf/30m.p350.w{width}.n1024.npz') as z:
                stop = 96 if m == 'fusion' else 256
                assert np.all(z['scanned'][:1024] == stop)
                keys = z['candidates'][:1024,:stop] // 4
            scope = 'full vectors only'
        def count(batch):
            return count_distinct(keys, batch)
    before, after = count(1), count(b)
    expected = float(r['pages_q'])*1024
    if m in ('ivf','fusion'):
        expected -= float(r['codes_Bq'])*1024/4096
    assert expected == after and 0 < after <= before
    return dict(method=m,B=b,scope=scope,per_query_sum=before,batch_sum=after,
                fewer_pages_pct=round(100*(1-after/before),5))

if __name__ == '__main__':
    with (A/'analysis/best.csv').open() as f:
        rows=[counts(r) for r in csv.DictReader(f)]
    out=csv.DictWriter(sys.stdout,fieldnames=rows[0],lineterminator='\n')
    out.writeheader()
    out.writerows(rows)

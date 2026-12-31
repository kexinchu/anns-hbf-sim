"""Historical paired clocks and list sharing counts, separate from the SG3 comparison."""
import json
from pathlib import Path
import sys

import numpy as np
from record import E, ROOT, sha

sys.path.insert(0, str(ROOT/'docs/research/hbf-gpu-ftl-audit-20261224'))
from audit import old, table, HASHES


def main(out):
    assert __debug__
    src = E/'gpu/device-001/production.npz'
    assert sha(src)==json.loads((E/'gpu/stable-001/summary.json').read_text())['inputs_sha']
    sharing = []
    with np.load(src) as z:
        pages = (z['sizes']+3)//4
        for r,rank in enumerate(np.split(z['rank'],2)):
            ids = np.concatenate([rank[:,:,:93],111727+rank[:,:,:38]],axis=-1)
            raw = int(pages[ids].sum())
            merged = sum(int(pages[np.unique(batch)].sum()) for batch in ids)
            pairs = int(z['sizes'][ids].sum())
            assert (merged,pairs)==(11559448,49491635)
            sharing.append(dict(rep=r,without_batch_merge=raw,merged=merged,
                                fraction_saved=1-merged/raw,scoring_pairs=pairs))
    history = []
    for run,key in [('design-l2page-001','normal_run_w16384'),
                    ('design-l2range-001','plain_w16384'),
                    ('host-largegraph-002','plain_w16384_0'),
                    ('host-largegraph-002','plain_w16384_100'),
                    ('host-gemmclock-001','plain_w16384_0'),
                    ('host-gemmclock-001','plain_w16384_100')]:
        rows = table(old(run,'summary.csv'))
        a,b = [next(x for x in rows if x['key']==f'{key}_{r}') for r in (0,1)]
        for x in (a,b):
            assert int(x['hits'])==9742 and float(x['pages_q'])*1024==11559448
            assert abs(float(x['qps'])*float(x['wall_ms'])-1024000)<0.00001
        history.append(dict(run=run,key=key,qps0=float(a['qps']),qps1=float(b['qps']),
                            pooled_qps=2048000/(float(a['wall_ms'])+float(b['wall_ms']))))
    assert history[1]['pooled_qps']==history[2]['pooled_qps']
    with out.open('x') as fp:
        json.dump(dict(input_sha=sha(src),batch_sharing=sharing,old_model_only=history,archive=HASHES,
                       code=sha(Path(__file__))),fp,indent=2)
        fp.write('\n')


if __name__=='__main__':
    main(Path(sys.argv[1]))

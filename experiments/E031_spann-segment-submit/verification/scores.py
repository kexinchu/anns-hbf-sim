"""Verify E031's actual rerank evidence against prior CPU keys and original posting counts."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from heap import EXP,ROOT

GR=(0,65536,131072,262144,524288)


def audit(raw):
    with (raw/'scores.csv').open() as f:
        rows=list(csv.DictReader(f))
    source=ROOT/'build/tier30/spann'
    with np.load(source/'staged/p35.npz') as f:
        ranks,active,old=f['selected_heads'],f['active'],f['answers']
    with np.load(source/'directory.npz') as f:
        lengths=np.diff(f['record_offsets'])
    with np.load(EXP/'E023_page-prune/verification/oracle.npz') as f:
        cpu=f['final'].reshape(32,64,10)
    truth=np.load(ROOT/'build/laion-ivf/scale/data/30m.gt.npy')[256:1280,:10]
    with np.load(EXP/'E025_shared-page/results/gpu-001/raw/trace.npz') as f:
        pages=np.diff(f['cuts'])
    config=json.loads((raw/'scores.json').read_text())
    batches=config['batches']
    assert batches in (1,32) and config['peak_bytes']<=7*2**30
    assert len(rows)==len(set((r['batch'],r['grain']) for r in rows))==batches*len(GR)
    total=0
    with np.load(raw/'keys.npz') as keyfile:
        for b in range(batches):
            selected=[r for r in rows if int(r['batch'])==b]
            assert {int(r['grain']) for r in selected}==set(GR)
            assert len({r['distance_sha256'] for r in selected})==1
            assert len({r['epoch'] for r in selected})==len(GR)
            ix=slice(64*b,64*(b+1))
            expected=int(lengths[ranks[ix][active[ix]]].sum())
            total+=expected
            for r in selected:
                g=int(r['grain'])
                assert int(r['queries'])==64 and int(r['records'])==expected and int(r['pages'])==pages[b]
                got=keyfile[f'b{b}_g{g}']
                assert got.dtype==np.uint64 and sha256(np.ascontiguousarray(got)).hexdigest()==r['top_sha256']
                np.testing.assert_array_equal(got,cpu[b])
                np.testing.assert_array_equal(got.astype('i4'),old[ix])
    hits=(cpu.reshape(2,1024,10,1).astype('i4')==truth[None,:,None,:]).any(3).sum((1,2)).tolist()
    assert hits==[9735,9735]
    return dict(batches=batches,variants=len(GR),candidate_distances_per_variant=total,
                ordered_query_answers_compared=batches*64*len(GR),hits_per_pass=hits,
                peak_bytes=config['peak_bytes'])


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))

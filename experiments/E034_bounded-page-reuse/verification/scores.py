"""Independently join all archived scores/keys to the CPU oracle and CUDA traces."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from opportunities import EXPERIMENTS, SQ, TRACE


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def audit(raw, bindings):
    source = EXPERIMENTS.parent/'build/tier30/spann'
    with np.load(TRACE) as z:
        cuts = z['cuts']
    with np.load(source/'directory.npz') as z:
        counts = np.diff(z['record_offsets'])
    with np.load(source/'staged/p35.npz') as z:
        selected, enabled, answers = z['selected_heads'], z['active'], z['answers']
    with np.load(EXPERIMENTS/'E023_page-prune/verification/oracle.npz') as z:
        keys = z['final'].reshape(32,64,10)
    truth = np.load(EXPERIMENTS.parent/'build/laion-ivf/scale/data/30m.gt.npy')[256:1280,:10]
    recall = [int((keys[j:j+16].astype('i4').reshape(1024,10,1)==truth[:,None,:]).any(axis=2).sum()) for j in (0,16)]
    gold = {int(r['batch']):r for r in rows(EXPERIMENTS/'E031_spann-segment-submit/results/scores-001/raw/scores.csv') if int(r['grain'])==262144}
    summary = json.loads((raw/'scores.json').read_text())
    data = rows(raw/'scores.csv')
    arms={'off','issue_first','issue_confirm','publish_first','publish_confirm'}
    assert set(summary['arms'])==arms and len(data)==len({(r['arm'],r['batch']) for r in data})==160
    bind = {}
    for arm in arms-{'off'}:
        h=np.fromfile(bindings/f'{arm}-hits.i64','<i8').reshape(-1,8)
        assert digest(h)==summary['binding_sha256'][arm]
        bind[arm]=h
    roots = np.unique(np.concatenate([h[:,2] for h in bind.values()]))
    assert summary['retained_distinct_roots_all_arms']==len(roots)
    refs=np.memmap(TRACE.parent/'refs.u16','<u2',mode='r',shape=(int(cuts[-1]),))
    with SQ.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==summary['commands_sha256']
    totals = {arm:dict(records=0,queries=0,hits=0,aliased_candidate_refs=0) for arm in sorted(arms)}
    with np.load(raw/'keys.npz') as archive:
        assert len(archive.files)==len(data)
        for r in data:
            b,arm=int(r['batch']),r['arm']
            subset=slice(b*64,(b+1)*64)
            assert int(r['queries'])==64 and int(r['commands'])==np.diff(cuts)[b]
            assert int(r['records'])==counts[selected[subset][enabled[subset]]].sum()
            assert r['distance_sha256']==gold[b]['distance_sha256']
            top = archive[f'b{b}_{arm}']
            np.testing.assert_array_equal(top,keys[b])
            np.testing.assert_array_equal(top.astype('i4'),answers[subset])
            assert digest(top)==gold[b]['top_sha256']==r['top_sha256']
            hits=[]
            if arm!='off':
                lo,hi=np.searchsorted(bind[arm][:,0],cuts[b:b+2])
                hits=bind[arm][lo:hi,0]
            assert int(r['hits'])==len(hits)
            assert int(r['aliased_candidate_refs'])==(int(refs[hits].sum()) if len(hits) else 0)
            for k in totals[arm]:
                totals[arm][k]+=int(r[k])
    assert all(t['records']==80_870_579 and t['queries']==2048 for t in totals.values())
    assert recall==summary['recall_hits_per_pass']==[9735,9735]
    return dict(recall_hits=recall, distinct_physical_roots=len(roots),per_arm=totals)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw',type=Path)
    p.add_argument('bindings',type=Path)
    a=p.parse_args()
    print(json.dumps(audit(a.raw,a.bindings),indent=2))

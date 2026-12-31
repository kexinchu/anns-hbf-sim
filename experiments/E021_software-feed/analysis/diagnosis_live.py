"""CPU audit of GT membership in p35 candidates. Live coverage is not measured recall."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

E = Path(__file__).resolve().parents[1]
ROOT = E.parents[1]
BASE = ROOT / 'build/tier30/spann'


def confirm(path, versions):
    with path.open('rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == versions[str(path.relative_to(ROOT))]


def source(name):
    # E016 is an independent sanity check for the query indexing logic.
    old = name == 'E016'
    folder = E.parent/'E016_batch-flow/results/gpu-001' if old else E/'results'/name
    manifest = json.loads((folder/'run.json').read_text())
    assert manifest['status'] == 'completed' and manifest['exit_code'] == 0
    file = folder/'raw'/('trace.npz' if old else 'checks.npz')
    confirm(file, manifest['raw_sha256'])
    with np.load(file) as z:
        if old:
            col = {k: v.astype('i8') for k, v in zip(z['columns'], z['data'].T)}
            start = col['b'].cumsum() - col['b']
            ids = np.flatnonzero((col['b'] == 64) & (col['split'] == 0))
            ids = ids[np.argsort(1024 * col['rep'][ids] + col['lo'][ids])]
            np.testing.assert_array_equal(1024 * col['rep'][ids] + col['lo'][ids], np.arange(0,2048,64))
            idx = (start[ids,None] + np.arange(64)).reshape(-1)
            return z['live_heads'][idx], z['live_active'][idx].astype(bool)
        ranks, active = z['live_rank'], z['live_active']
        assert ranks.shape == active.shape == (32,64,35)
        assert np.all((active == 0) | (active == 1))
        return ranks.reshape(2048,35), active.reshape(2048,35).astype(bool)


def main(name):
    live, dyn = source(name)
    historical,h_on = source('E016')
    print('vs E016 online, rank rows different',int(np.any(live!=historical,axis=1).sum()),
          'mask rows different',int(np.any(dyn!=h_on,axis=1).sum()))
    old = E.parent/'E020_return-path/results/owners-001/raw/summary.json'
    confirm(old, json.loads((old.parents[1]/'run.json').read_text())['raw_sha256'])
    checks = json.loads(old.read_text())['inputs']
    gt_file = ROOT/'build/laion-ivf/scale/data/30m.gt.npy'
    for p in (BASE/'staged/p35.npz', BASE/'directory.npz', BASE/'posting_ids.i32', gt_file):
        confirm(p, checks)
    with np.load(BASE/'staged/p35.npz') as f:
        fixed, active, ans = f['selected_heads'], f['active'], f['answers']
    with np.load(BASE/'directory.npz') as f:
        heads, off, counts = f['heads'], f['record_offsets'], f['counts']
    posting = np.memmap(BASE/'posting_ids.i32','<i4','r')
    assert off[0] == 0 and off[-1] == len(posting) and np.array_equal(np.diff(off), counts)
    true = np.load(gt_file)[256:1280]
    for ranks,mask in [(live,dyn),(fixed,active)]:
        assert ranks.shape == mask.shape == (2048,35)
        assert ranks.dtype.kind in 'iu' and 0 <= ranks.min() and ranks.max() < len(heads)
        assert np.all(np.diff(np.sort(ranks.astype('i8'),axis=1),axis=1) > 0)
        assert (counts[ranks[mask]] > 0).all()
    for ids in [true,ans]:
        assert (np.diff(np.sort(ids,axis=1),axis=1)>0).all()
    def candidates(rank,mask):
        # Include seed vectors even if a head has no active posting list.
        return np.concatenate([heads[rank[:10]]] + [posting[off[h]:off[h+1]] for h in rank[mask]])
    print('vs fixed, rank rows different',int(np.any(live!=fixed,axis=1).sum()))
    rows = []
    stamp = np.zeros(30_000_000,dtype='u2')
    for i,(fa,ma,fl,ml) in enumerate(zip(fixed,active,live,dyn)):
        qid = i % 1024
        gt = true[qid]
        fc = candidates(fa,ma)
        lc = candidates(fl,ml)
        # Unique positive epochs, including duplicate entries in the same query.
        stamp[fc] = 2*i+1
        ft = stamp[gt] == 2*i+1
        assert (stamp[ans[i]]==2*i+1).all()
        stamp[lc] = 2*i+2
        lt = stamp[gt] == 2*i+2
        truth = np.isin(gt,ans[i])
        assert np.array_equal(ft,truth)
        rows.append(dict(rep=i//1024,qid=qid,active_set_changed=int(set(fa[ma])!=set(fl[ml])),
                         seed_set_changed=int(set(fa[:10])!=set(fl[:10])),
                         frozen_active=ma.sum(),live_active=ml.sum(),
                         frozen_records=len(fc)-10,live_records=len(lc)-10,
                         frozen_hits=truth.sum(),frozen_covered=ft.sum(),live_covered=lt.sum(),
                         lost=int((ft & ~lt).sum()),added=int((lt & ~ft).sum())))
    assert sum(r['frozen_hits'] for r in rows)==19470
    if name == 'E016':
        assert sum(r['active_set_changed'] for r in rows)==345
    path = E/'analysis'/('diagnosis_live_'+name+'.csv')
    with path.open('w') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for p in [0,1,'all']:
        sub = [r for r in rows if p=='all' or p==r['rep']]
        total = {k:int(sum(x[k] for x in sub)) for k in list(rows[0])[2:]}
        total['per_query_changed']=sum(bool(x['lost']+x['added']) for x in sub)
        total['live_coverage']=total['live_covered']/(len(sub)*10)
        assert total['live_covered']==total['frozen_hits']+total['added']-total['lost']
        print(name,p,total)
    print('Membership of GT IDs in live candidates only. No live scoring, ordering or recall verification.')


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run_id',nargs='?',default='gpu-001')
    main(ap.parse_args().run_id)

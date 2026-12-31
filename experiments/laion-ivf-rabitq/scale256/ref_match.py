"""Repeat only the matched bandwidth check for an existing reference point."""
import sys
import json
import numpy as np
from reference_strong import DEST, OUT, small, freeze, Spill, group_counts, matched_trials

def run(n):
    pending = {}
    for mode in ('hbf-256', 'hbf-feedback-all'):
        path = DEST / f'{n}m.{mode}.json'
        if path.exists():
            record = json.loads(path.read_text())
            if not all(t.get('media_idles_paced') for t in record['matched']):
                pending[mode] = (path, record)
    if not pending:
        return
    p={1:20,10:200,30:480}[n]
    ep=Spill(n) if n==30 else small(n)
    ep.params={'fixed':(p,256)}
    if n==30:
        ep.k=512;ep.freeze_short(p)
    else:
        freeze(ep,1,p)
    filename=f'{n}m.p{p}.k512.final.npz' if n==30 else f'{n}m.p{p}.shared.npz'
    with np.load(OUT/filename) as f:
        labels=f['ids'][256:]
    short=np.load(OUT/f'{n}m.p{p}.k512.short.npy')[256:] if n==30 else np.zeros((1024,0),'i4')
    bytes_q=group_counts(labels,short,1)[:,:2].sum(1)*4096
    for mode, (file, record) in pending.items():
        record.setdefault('previous_matched',record['matched'])
        record['matched']=matched_trials(ep,mode,bytes_q)
        file.write_text(json.dumps(record,indent=2))
if __name__=='__main__':run(int(sys.argv[1]))

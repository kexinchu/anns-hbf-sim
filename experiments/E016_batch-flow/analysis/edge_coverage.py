"""Diagnostic: compare live vs fixed posting counts and exact GT membership.
Coverage is an upper bound on Recall@10 and does not resolve FP16 ties.
"""
from pathlib import Path
import csv, hashlib, json
import numpy as np
exp=Path(__file__).resolve().parents[1]
base=Path('build/tier30/spann')
files=[base/'validation/gt_final.npz',base/'directory.npz',base/'staged/p35.npz',Path('build/laion-ivf/scale/data/30m.gt.npy'),exp/'results/edge-001/raw/trace.npz']
member,layout,archive,gt,trace=map(np.load,files)
gt=gt[256:1280]
pos=np.searchsorted(member['ids'],gt)
assert np.array_equal(member['ids'][pos],gt)
owners=member['heads'][pos]
resident=member['ids_that_are_heads'][pos]
heads=layout['heads'];counts=layout['counts']
a=trace['data']
qid=np.concatenate([np.arange(int(r[1]),int(r[1]+r[2]))+int(r[0])*1024 for r in a])
b=np.repeat(a[:,22].astype(int),a[:,2].astype(int))
split=np.repeat(a[:,3].astype(int),a[:,2].astype(int))
def covers(rank,mask):
    eligible=[]
    for f in range(0,len(qid),1024):
        sl=slice(f,f+1024)
        ids=qid[sl]%1024
        probes=np.where(mask[sl],rank[sl].astype('i4'),-2)
        cover=(owners[ids,:,:,None]==probes[:,None,None,:]).any((2,3))
        cover &= ~resident[ids]
        cover |= (gt[ids,:,None]==heads[rank[sl,:10]][:,None,:]).any(2)
        eligible.append(cover)
    return np.concatenate(eligible),np.sum(counts[rank]*mask,axis=1)
ref,n=covers(archive['selected_heads'][qid],archive['active'][qid])
live,m=covers(trace['live_heads'],trace['live_active'])
matches=(gt[qid%1024,:,None]==trace['answer'][:,None,:]).any(2)
assert (ref|~matches).all()
rows=[]
for size,part in sorted(set(zip(b,split))):
    ix=(b==size)&(split==part)
    assert ix.sum()==2048
    rows.append(dict(b=size,split=part,recall=matches[ix].mean(),fixed_coverage=ref[ix].mean(),live_coverage=live[ix].mean(),
                     queries_with_changed_gt_coverage=(live[ix]!=ref[ix]).any(1).sum(),fixed_records=n[ix].mean(),live_records=m[ix].mean(),record_change_pct=100*(m[ix].sum()/n[ix].sum()-1)))
with (exp/'analysis/edge-coverage.csv').open('w') as out:
    w=csv.DictWriter(out,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(exp/'analysis/edge-coverage-inputs.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2)+'\n')

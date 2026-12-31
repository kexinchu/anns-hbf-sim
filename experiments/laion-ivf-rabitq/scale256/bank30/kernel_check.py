"""Check native score equality, exact boundary ties, fixed Top-256 and CPU reranking."""
import json
from pathlib import Path
import sys
import hashlib
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'delta30'))
from check_answers import raw_scorer,hits,STRICT,DATA
from kernel_bank import OUT

p=OUT/'trace.npz'
with np.load(p) as z:
    native=z['legacy_short_ids']; ds=z['legacy_short_scores']; result={}
    for mode in ('bank','score','trace'):
        ids=z[mode+'_short_ids'];ss=z[mode+'_short_scores'];ties=[];same=0
        for i,(a,b,sa,sb) in enumerate(zip(native,ids,ds,ss)):
            x=np.argsort(a);y=np.argsort(b)
            shared,ix,iy=np.intersect1d(a,b,return_indices=True)
            np.testing.assert_array_equal(sa[ix],sb[iy])
            np.testing.assert_array_equal(np.sort(sa),np.sort(sb))
            if len(shared)==512:same+=1;continue
            only_a=np.setdiff1d(np.arange(512),ix);only_b=np.setdiff1d(np.arange(512),iy)
            assert np.all(sa[only_a]==sa.max()) and np.all(sb[only_b]==sa.max()),(i,mode)
            ties.append({'query':i,'exclusive_per_arm':len(only_a),'kth_score':float(sa.max())})
        result[mode]={'identical_set':same,'boundary_ties':ties}
    caps=np.diff(z['delta_page_offsets'])
    assert int(caps.sum())==len(z['bank_page_ids'])==len(z['score_page_ids'])
    for i in range(256):
        for m in ('score','bank'):
            s=slice(*z[m+'_page_offsets'][i:i+2]);d=slice(*z['delta_page_offsets'][i:i+2])
            a=z[m+'_page_ids'][s]
            assert len(np.unique(a))==len(a)
            np.testing.assert_equal(np.bincount(z[m+'_group'][s],minlength=4),np.bincount(z['delta_group'][d],minlength=4))
long=np.load(STRICT/'30m.p480.k512.final.npz')['ids'][256:];ref=np.load(STRICT/'30m.strict.answers.npy')
q=np.load('build/laion-ivf/graph-v1/query.npy')[:1024]
truth=np.load(DATA/'30m.gt.npy')[256:]
score=raw_scorer()
for i,(row,vec,expected) in enumerate(zip(long,q,ref)):
    assert len(np.unique(row))==256
    d=score(row,vec)
    positions=np.asarray([np.flatnonzero(row==x)[0] for x in expected])
    np.testing.assert_array_equal(np.sort(d)[:10],d[positions])
result.update(queries=len(q),physical_credits=int(caps.sum()),fixed_top256_id_sha256=hashlib.sha256(long.tobytes()).hexdigest(),fixed_top10_id_sha256=hashlib.sha256(ref.tobytes()).hexdigest(),
              fixed_recall_at10=float(hits(ref,truth).sum()/(10*len(q))),trace_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),fixed_top10_cpu_exact_distances_agree=True)
(OUT/'check.json').write_text(json.dumps(result,indent=2)+'\n')
print({k:result[k] for k in ('queries','physical_credits','fixed_recall_at10')})

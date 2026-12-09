"""Validation-only next-parent prediction quality, before latency selection."""
from pathlib import Path
import gzip,json
from collections import Counter
import numpy as np
from surrogates import Surrogate
R=Path(__file__).resolve().parent
queries=json.load(gzip.open(R/'validation_causal.json.gz','rt'));vectors=np.load(R/'validation_queries.npy');out={}
for name in ['pq4','pq8','pq16','pca4','pca8','pca16']:
    model=Surrogate(name);counts=Counter();quartiles=[Counter() for _ in range(4)]
    for q,vector in zip(queries,vectors):
        prepared=model.prepare(vector)
        for wi in range(1,len(q['demands'])-1):
            known=q['queue'][wi];new=q['frontier_nodes'][wi];truth=q['parents'][wi+1]
            ids=known[:1]+new;assert truth in ids,(name,wi,truth)
            scores=model.score(prepared,ids);order=np.argsort(scores,kind='stable');rank=[ids[j] for j in order]
            c=Counter(stages=1,known_parent=int(bool(known) and truth==known[0]),new_parent=int(truth in new))
            for k in [1,2,4,8]:c[f'top{k}_correct']=int(truth in rank[:k])
            winner=rank[0];c['predicted_new']=int(winner in new);c['false_new_promotion']=int(winner in new and truth not in new);c['correct_when_new']=int(winner==truth and truth in new);c['correct_when_known']=int(winner==truth and truth not in new)
            counts.update(c);quartiles[min(3,wi*4//len(q['demands']))].update(c)
    def finalize(c):
        r=dict(c);r.update({f'top{k}_accuracy':c[f'top{k}_correct']/c['stages'] for k in [1,2,4,8]})
        r['new_parent_accuracy']=c['correct_when_new']/max(1,c['new_parent']);r['known_parent_accuracy']=c['correct_when_known']/max(1,c['known_parent']);return r
    out[name]={'all':finalize(counts),'quartiles':[finalize(c) for c in quartiles]};print(name,out[name]['all'],flush=True)
    (R/'predictor_validation_diagnosis.json').write_text(json.dumps(out,indent=2))

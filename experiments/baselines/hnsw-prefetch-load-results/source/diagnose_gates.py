"""Validation-only gate diagnostics; no fitting and no fresh labels."""
from pathlib import Path
import gzip,json
from collections import Counter
import numpy as np
R=Path(__file__).resolve().parent
queries=json.load(gzip.open(R/'validation_causal.json.gz','rt'));out={}
for name in ['pq4','pq8','pq16','pca4','pca8','pca16','pq4c','pq8c','pq16c','pq4t','pq8t','pq16t']:
    z=np.load(R/f'validation_{name}_scores.npz');qwo=z['query_wave_offsets'];qo=z['queue_offsets'];fo=z['frontier_offsets'];qs=z['queue_scores'];fs=z['frontier_scores'];counts={gate:Counter() for gate in [.8,.9,1.,1.1,1.2]};top=Counter()
    for qi,q in enumerate(queries):
        for wi in range(1,len(q['parents'])-1):
            w=qwo[qi]+wi;known=q['queue'][wi];new=q['frontier_nodes'][wi];truth=q['parents'][wi+1]
            qscore=qs[qo[w]] if known else np.inf;frontscores=fs[fo[w]:fo[w+1]]
            j=int(np.argmin(frontscores)) if len(new) else None
            for gate,c in counts.items():
                promote=j is not None and (not known or float(frontscores[j])<gate*float(qscore));winner=new[j] if promote else known[0]
                c['stages']+=1;c['correct']+=int(winner==truth);c['promoted']+=int(promote);c['correct_promotion']+=int(promote and winner==truth);c['false_promotion_over_known']+=int(promote and truth in known)
                c['new_parent']+=int(truth in new);c['known_parent']+=int(truth in known)
                c['correct_when_new']+=int(winner==truth and truth in new);c['correct_when_known']+=int(winner==truth and truth in known)
            ids=known[:1]+new;sc=([qscore] if known else [])+frontscores.tolist();rank=[ids[i] for i in np.argsort(sc,kind='stable')]
            for k in [1,2,4,8]:
                top[f'top{k}']+=int(truth in rank[:k])
                top[f'new_top{k}']+=int(truth in rank[:k] and truth in new)
                top[f'known_top{k}']+=int(truth in rank[:k] and truth in known)
            top['stages']+=1
            top['new_stages']+=int(truth in new);top['known_stages']+=int(truth in known)
    out[name]={'gates':{str(g):{**dict(c),'accuracy':c['correct']/c['stages'],'promotion_precision':c['correct_promotion']/max(1,c['promoted']),
        'new_parent_accuracy':c['correct_when_new']/max(1,c['new_parent']),'known_parent_accuracy':c['correct_when_known']/max(1,c['known_parent'])} for g,c in counts.items()},
        'topk':{f'top{k}':top[f'top{k}']/top['stages'] for k in [1,2,4,8]},
        'conditional_new':{'stages':top['new_stages'],**{f'top{k}':top[f'new_top{k}']/max(1,top['new_stages']) for k in [1,2,4,8]}},
        'conditional_known':{'stages':top['known_stages'],**{f'top{k}':top[f'known_top{k}']/max(1,top['known_stages']) for k in [1,2,4,8]}}}
    print(name,out[name]['topk'],flush=True)
    (R/'gate_validation_diagnosis.json').write_text(json.dumps(out,indent=2))

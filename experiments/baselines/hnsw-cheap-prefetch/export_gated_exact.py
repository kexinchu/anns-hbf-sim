"""Offline references ONLY for residency-gated baseline scoring.

These full scores must never be exposed to PQ/PCA predictors. Consumers may
read an individual entry only after establishing that its raw vector resides
in the common upper-vector HBM set, train-selected pinned pages, or current
causal cache state. The file itself is not a legal unfiltered feature source.
"""
from pathlib import Path
import gzip,json,hashlib
import numpy as np
R=Path(__file__).resolve().parent
x=np.load(R.parent/'hnsw-layout-generalization/data/base.npy',mmap_mode='r');meta={}
for split in ['validation','fresh']:
    trace=json.load(gzip.open(R/f'{split}_causal.json.gz','rt'));vectors=np.load(R/f'{split}_queries.npy')
    target=R/f'{split}_exact_frontier.json.gz'
    with gzip.open(target,'wt',compresslevel=1) as f:
        f.write('[')
        for qi,(q,v) in enumerate(zip(trace,vectors)):
            scores=[]
            for ids in q['frontier_nodes']:
                delta=x[ids]-v;scores.append(np.einsum('nd,nd->n',delta,delta).tolist())
            if qi:f.write(',')
            json.dump({'query_id':q['query_id'],'frontier_scores':scores},f,separators=(',',':'))
        f.write(']')
    meta[split]={'queries':len(trace),'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'use':'offline reference for residency-gated exact baseline only; never predictor input'}
    print(split,'done',flush=True)
(R/'gated_exact_metadata.json').write_text(json.dumps(meta,indent=2))

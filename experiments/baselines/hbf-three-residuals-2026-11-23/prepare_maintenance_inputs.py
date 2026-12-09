#!/usr/bin/env python3
"""Export genuine local SIFT vectors only; no generated updates or execution events.

Requires numpy/h5py. The 150k rows support a proposed 100k-base/50k-pool
constructed native benchmark. Existing full-1M ground truth is NOT exported.
"""
from pathlib import Path
import hashlib,json,struct
import numpy as np
import h5py
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'hnsw-layout-generalization/data/sift-128-euclidean.hdf5'
OUT=ROOT/'maintenance_inputs'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def write_fbin(path,a):
    # Exclusive creation prevents accidental overwrite of evidence.
    with path.open('xb') as f:
        f.write(struct.pack('<II',*a.shape));np.asarray(a,dtype='<f4').tofile(f)

OUT.mkdir(exist_ok=True)
with h5py.File(SOURCE,'r') as f:
    dataset_shapes={k:list(v.shape) for k,v in f.items()}
    vectors=np.asarray(f['train'][:150000],dtype='<f4')
    queries=np.asarray(f['test'][:256],dtype='<f4')
write_fbin(OUT/'sift_first150k.fbin',vectors)
write_fbin(OUT/'sift_query_first256.fbin',queries)
manifest={'status':'input export only; no index execution or update trace generated',
 'source':str(SOURCE),'source_sha256':sha(SOURCE),'dataset_shapes':dataset_shapes,
 'selection':'train rows [0,150000), test rows [0,256), original order; no quality/performance selection',
 'proposed_constructed_workload':{'initial_base_rows':[0,100000],'disjoint_pool_rows':[100000,150000]},
 'metric':'squared L2 on preserved float32 SIFT data',
 'ground_truth':'not exported; full-1M neighbors invalid for changing subset. Recompute exact truth on each evaluated active set.',
 'execution_events':None,'updates':None,'production_arrivals':None,
 'outputs':{p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in OUT.glob('*.fbin')},
 'exporter_sha256':sha(Path(__file__))}
with (OUT/'manifest.json').open('x') as f:json.dump(manifest,f,indent=2)
print(json.dumps(manifest,indent=2))

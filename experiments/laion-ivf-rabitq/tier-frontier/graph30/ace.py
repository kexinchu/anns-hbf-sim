"""Out-of-core cuVS ACE global graph build over the physical source matrix."""
import argparse
import os
from pathlib import Path
from time import perf_counter
import numpy as np
from cuvs.neighbors import cagra

parser=argparse.ArgumentParser()
parser.add_argument('--rows',type=int,default=30000000)
parser.add_argument('--parts',type=int,default=192)
parser.add_argument('--dir',type=Path,default=Path('build/tier30/graph/ace'))
args=parser.parse_args()
folder=args.dir.resolve()
folder.mkdir(parents=True,exist_ok=True)
d=np.memmap('build/laion-ivf/scale/data/30m.f16',dtype='f2',mode='r',shape=(args.rows,512))
params=cagra.IndexParams(metric='sqeuclidean',build_algo='ace',graph_degree=64,
    intermediate_graph_degree=96,
    ace_params=cagra.AceParams(npartitions=args.parts,ef_construction=120,use_disk=True,
        build_dir=str(folder),max_host_memory_gb=8,max_gpu_memory_gb=6.2))
t=perf_counter()
print('start',d.shape,args.parts,flush=True)
index=cagra.build(params,d)
print('complete seconds',perf_counter()-t,flush=True)
for p in folder.rglob('*'):
    print('artifact',p,p.stat().st_size,flush=True)
    if p.is_file() and p.stat().st_size>=args.rows*4:
        name=folder.parent/(p.name+'.saved')
        if not name.exists(): os.link(p,name)
del index,params

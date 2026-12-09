"""Fit one static vector packing using graph edges and training expansion history."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import numpy as np

ROOT = Path(__file__).resolve().parent

def edges(traces, parents, mode):
    weights=defaultdict(float)
    for query, expansion_parents in zip(traces,parents):
        prior_parents=[]
        seen=set()
        for wave,parent in zip(query,expansion_parents):
            if not wave: continue
            # Every donor has already been demanded. Parent is the structural anchor.
            donors=([int(parent)] if int(parent) in seen else [])
            if mode=='temporal':
                donors=list(dict.fromkeys(donors+prior_parents[-4:]))
            width=len(wave)
            reward=1.0 if mode=='coaccess' else 1.0/width
            for child in wave:
                for rank,donor in enumerate(donors):
                    if donor==child:continue
                    u,v=sorted((int(child),donor))
                    weights[u,v]+=reward/(rank+1)
            seen.update(map(int,wave))
            if int(parent) in seen:prior_parents.append(int(parent))
    return weights

def fit(traces,parents,graph,fallback,output,capacity,mode):
    values=edges(traces,parents,mode)
    dtype=np.dtype([('u','<u4'),('v','<u4'),('score','<f4')])
    payload=np.empty(len(values),dtype=dtype)
    for i,((u,v),weight) in enumerate(values.items()):payload[i]=(u,v,weight)
    edge_path=output.with_suffix('.edges.bin')
    payload.tofile(edge_path)
    path=output.with_suffix('.bin')
    subprocess.run([str(ROOT/'pack_native'),str(graph),str(edge_path),str(fallback),str(path),str(capacity)],check=True)
    layout=np.fromfile(path,dtype='<u4')
    counts=np.bincount(layout)
    assert counts.max()<=capacity and len(counts)==(len(layout)+capacity-1)//capacity
    assert counts.min()>0
    np.save(output,layout)
    return layout

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--trace',type=Path,required=True)
    p.add_argument('--parents',type=Path,required=True)
    p.add_argument('--graph',type=Path,required=True)
    p.add_argument('--fallback',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--capacity',type=int,default=8)
    a=p.parse_args()
    traces=json.loads(a.trace.read_text());parents=json.loads(a.parents.read_text())
    a.output.mkdir(exist_ok=True,parents=True)
    for mode in ['coaccess','frontier','temporal']:
        fit(traces,parents,a.graph,a.fallback,a.output/f'{mode}.npy',a.capacity,mode)

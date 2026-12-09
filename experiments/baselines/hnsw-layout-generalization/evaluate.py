"""Freeze method choice on validation, then evaluate independent HNSW traces."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from replay import Config, replay, summarize
from bank_layout import fit_banks

ROOT=Path(__file__).resolve().parent

def load_trace(split,io=False):
    return json.loads((ROOT/f'{split}{'_io' if io else ''}_trace.json').read_text())

def layouts(n,capacity):
    result={'original':np.arange(n,dtype=np.int64)//capacity}
    for file in (ROOT/'layouts').glob('*.npy'):
        if file.stem.endswith('_banks'):continue
        values=np.load(file)
        if values.shape!=(n,):continue
        # Baseline outputs rank, candidate packers output page.
        result[file.stem]=values//capacity if values.max()>=n//capacity+1 else values
    for name,values in result.items():
        count=np.bincount(values)
        assert count.max()<=capacity and len(count)==(n+capacity-1)//capacity,(name,count.max())
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--split',choices=['validation','test'],required=True)
    p.add_argument('--fit-banks',action='store_true')
    p.add_argument('--io',action='store_true')
    p.add_argument('--methods',nargs='*')
    p.add_argument('--host-pages',type=int,default=0)
    p.add_argument('--sense',type=float,default=2.72)
    p.add_argument('--output',choices=['useful','full'],default='full')
    a=p.parse_args()
    n=len(np.load(ROOT/'data/base.npy',mmap_mode='r'))
    cfg=Config(vector_bytes=512,sense_us=a.sense,host_cache_pages=a.host_pages,output=a.output)
    traces=load_trace(a.split,a.io)
    choices=layouts(n,8)
    if a.methods:choices={name:choices[name] for name in a.methods}
    train=load_trace('train',a.io) if a.fit_banks else None
    results={}
    for name,layout in choices.items():
        for mapping in ['interleave','trained']:
            path=ROOT/'layouts'/f'{name}_banks.npy'
            if mapping=='trained':
                if not path.exists():
                    if not a.fit_banks:continue
                    start=time.perf_counter()
                    banks=fit_banks(train,layout)
                    np.save(path,banks)
                    print('fit bank',name,round(time.perf_counter()-start,2),flush=True)
                banks=np.load(path)
            else:banks=None
            start=time.perf_counter()
            rows=replay(traces,layout,banks,cfg)
            key=f'{name}_{mapping}'
            results[key]={'summary':summarize(rows),'per_query':rows}
            print(key,results[key]['summary'],round(time.perf_counter()-start,2),flush=True)
    suffix=f'{a.split}{'_io' if a.io else ''}_{a.output}_host{a.host_pages}_tr{a.sense}'
    path=ROOT/f'{suffix}.json'
    existing=json.loads(path.read_text()) if path.exists() else {}
    existing.update(results)
    path.write_text(json.dumps(existing,indent=2))
if __name__=='__main__':main()

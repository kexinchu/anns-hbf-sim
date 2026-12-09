"""Matched incremental HBM accounting and train-only pinned-page helpers.

Payload bookkeeping is a modeled compact implementation, not Python object RAM.
Cold and train-hot cache regimes must be compared separately for both methods.
"""
from pathlib import Path
from collections import Counter
import hashlib,json
import numpy as np

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'hnsw-layout-generalization'
N=1_000_000
NPAGES=125_000
PAGE_BYTES=4096
CACHE_METADATA_BYTES=16
CACHE_DIRECTORY_BYTES=NPAGES*4

def ledger(pool_mib, method_metadata=None, concurrency=1):
    """Metadata accepts explicit full code/assets bytes and per-query scratch."""
    meta=method_metadata or {}
    payload=int(meta.get('code_bytes',0))
    assets=int(meta.get('asset_bytes',meta.get('model_bytes',0)))
    # Native scorer owns a vector reserved for 128 (score,id) pairs.
    ranking=int(meta.get('ranking_scratch_bytes',1024 if payload else 0))
    scratch=(int(meta.get('query_scratch_bytes',0))+ranking)*int(concurrency)
    total=int(pool_mib*1024*1024)
    fixed=payload+assets+scratch+CACHE_DIRECTORY_BYTES
    remaining=total-fixed
    pages=max(0,remaining//(PAGE_BYTES+CACHE_METADATA_BYTES))
    used=fixed+pages*(PAGE_BYTES+CACHE_METADATA_BYTES)
    return dict(pool_mib=pool_mib,pool_bytes=total,concurrency=concurrency,
                code_bytes=payload,asset_bytes=assets,query_scratch_bytes=scratch,ranking_scratch_bytes_per_query=ranking,
                cache_directory_bytes=CACHE_DIRECTORY_BYTES,cache_metadata_bytes_per_page=CACHE_METADATA_BYTES,
                cache_pages=pages,cache_payload_bytes=pages*PAGE_BYTES,
                cache_entry_metadata_bytes=pages*CACHE_METADATA_BYTES,
                feasible=remaining>=0,accounted_bytes=used,unused_bytes=total-used,
                common_graph_upper_vectors_maps_search_state='same for both; excluded from incremental pool')

def cache_plan(budget_ledger,pin_fraction=0.):
    assert budget_ledger['feasible'] and 0<=pin_fraction<=1
    n=budget_ledger['cache_pages'];pinned=int(n*pin_fraction)
    return dict(pin_fraction=pin_fraction,pinned_pages=pinned,lru_pages=n-pinned,
                pinned_prefill_bytes=pinned*PAGE_BYTES,
                total_cache_pages=n)

def fit_hot_order(layout,vector_page):
    """Count each page at most once per train query: first-cold read opportunity."""
    target=ROOT/f'{layout}_train_hot_order.npy'
    source=OLD/'train4096_io_trace.json'
    digest=hashlib.sha256(np.asarray(vector_page,dtype=np.int64).tobytes()).hexdigest()
    info=target.with_suffix('.json')
    if target.exists() and info.exists():
        record=json.loads(info.read_text())
        if record['vector_page_sha256']==digest:return np.load(target)
    traces=json.loads(source.read_text());counts=np.zeros(NPAGES,dtype=np.int32)
    for query in traces:
        pages={int(vector_page[v]) for wave in query for v in wave}
        counts[list(pages)]+=1
    # Stable explicit tie ordering: page ID ascending, independent of test.
    order=np.lexsort((np.arange(NPAGES),-counts)).astype(np.int32)
    np.save(target,order);np.save(ROOT/f'{layout}_train_hot_frequency.npy',counts)
    info.write_text(json.dumps(dict(training_queries=len(traces),training_file=str(source),
       training_file_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
       vector_page_sha256=digest,score='number of training queries needing the page at least once',
       tie='page ID ascending',test_inputs_used=False),indent=2))
    return order

def pinned_mask(hot_order,count):
    mask=np.zeros(NPAGES,dtype=bool);mask[np.asarray(hot_order[:count],dtype=np.int64)]=True
    return mask

def filter_pinned(query,vector_page,pinned_pages):
    """Remove warm physical requests, never remove scoring candidates or waves.

    Predictor code should retain frontier_nodes, queue IDs/scores and encoded
    scoring inputs. Only demands and neighbor-address lists are filtered.
    """
    mask=pinned_pages if isinstance(pinned_pages,np.ndarray) and pinned_pages.dtype==bool else None
    pins=None if mask is not None else set(map(int,pinned_pages))
    def keep(v):
        p=int(vector_page[v]);return not bool(mask[p]) if mask is not None else p not in pins
    q=dict(query)
    q['demands']=[[int(v) for v in w if keep(v)] for w in query['demands']]
    for field in ('predictions','frontier_predictions'):
        if field in query:q[field]=[[[int(v) for v in g if keep(v)] for g in wave] for wave in query[field]]
    q['pinned_demand_vectors']=sum(map(len,query['demands']))-sum(map(len,q['demands']))
    q['pinned_cache_assumption']='train-selected pages already resident; prefill is one-time, not free per query'
    return q

if __name__=='__main__':
    layouts={
       'gorder':np.load(ROOT.parent/'hnsw-layout-diagnosis/objective_long_0.npy'),
       'porder':np.load(OLD/'layouts/porder4096_strict.npy')//8}
    for name,p in layouts.items():fit_hot_order(name,p)
    print(json.dumps([ledger(mib) for mib in [8,16,32]],indent=2))

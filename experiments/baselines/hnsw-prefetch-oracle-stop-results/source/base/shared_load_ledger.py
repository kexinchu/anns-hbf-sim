"""Shared incremental-HBM ledger plus explicit common deployment payload.

This is compact deployment accounting, not Python or native FAISS allocator RAM.
The same max-active capacity and control reserves apply to both methods.
"""
from pathlib import Path
import json,math
from budget import ledger as incremental_ledger
R=Path(__file__).resolve().parent

def shared_ledger(method='ordinary',pool_mib=16,max_active=32,global_spec_window=512,heap_capacity=16384,max_frontier=32,per_query_window_capacity=128):
    meta=json.loads((R/'code_metadata.json').read_text())['methods'].get(method,{})
    assert method in ('ordinary','pq8t')
    incremental=incremental_ledger(pool_mib,meta,max_active)
    per_query={'visited_bitset_bytes':math.ceil(1_000_000/8),'candidate_heap_bytes':heap_capacity*8,'result_heap_bytes':64*8,'query_vector_bytes':128*4,'frontier_raw_staging_bytes':max_frontier*128*4,'deferred_free_source_page_reserve_bytes':max_frontier*4096,'prefetch_workspace_bytes':512*8}
    per_query_total=sum(per_query.values())
    # At most32 distinct current demand pages/query, in addition to the global
    # unique speculative page window. Merged physical reads count only once.
    physical_read_capacity=global_spec_window+max_active*max_frontier
    global_control={'physical_read_records_bytes':physical_read_capacity*64,'query_read_references_bytes':max_active*(per_query_window_capacity+max_frontier)*8}
    common=max_active*per_query_total+sum(global_control.values())
    return {'method':method,'max_active':max_active,'incremental':incremental,'common_search_control':{'per_query':per_query,'per_query_total_bytes':per_query_total,'max_active_reserved_bytes':max_active*per_query_total,'global':global_control,'physical_read_record_capacity':physical_read_capacity,'per_query_window_capacity':per_query_window_capacity,'global_spec_window':global_spec_window,'total_bytes':common,'candidate_heap_capacity_entries':heap_capacity,'source_retention_semantics':'up to32 current-wave page allocations per active query remain alive after logical LRU eviction until fused gather+exact completes; no copy and no extra cache hits for new queries; duplicate physical refs conservatively budgeted separately','representation':'modeled compact deployment payload; not native FAISS memory; fixed capacities, fail on overflow'},'incremental_plus_common_search_control_bytes':incremental['pool_bytes']+common,'shared_index_scope':'graph, upper raw vectors, vector/page/bank maps equal and excluded from both incremental budgets; add their identical deployment footprint separately','ingress_scope':'not-yet-admitted arrivals reside in external workload/host queue, no per-query GPU search allocation until admission','cache_scope':'ONE shared raw LRU and ONE pin set; ONE global code/codebook copy; max_active private PQ scratch reserved upfront, never per-query16MiB cache'}

if __name__=='__main__':
    import socket,gzip,hashlib
    assert socket.gethostname().startswith(('cloudsys','kexin-server'))
    capacity=[]
    files=sorted(set(R.glob('*_causal.json.gz'))|set((R.parent/'hnsw-prefetch').glob('*_causal.json.gz')))
    for p in files:
        with gzip.open(p,'rt') as f:records=json.load(f)
        totals=[sum(q['compute_counts']) for q in records]
        front=[len(w) for q in records for w in q.get('frontier_nodes',q['demands'])]
        assert max(totals,default=0)<=16384,(str(p),max(totals))
        assert max(front,default=0)<=32,(str(p),max(front))
        capacity.append({'path':str(p),'queries':len(records),'max_total_scored':max(totals,default=0),'max_frontier':max(front,default=0),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
    out={'host':socket.gethostname(),'main':[shared_ledger(m) for m in ['ordinary','pq8t']],'trace_capacity_checks':capacity,'scope':'Static storage-capacity audit only; no query replay/latency/tuning; includes already-used confirmation trace only to check fixed allocation cannot overflow.'}
    (R/'shared_load_ledger_audit.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))

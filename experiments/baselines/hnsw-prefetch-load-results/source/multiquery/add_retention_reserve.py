from pathlib import Path
r=Path(__file__).resolve().parent.parent
p=r/'shared_load_ledger.py';s=p.read_text();a="'frontier_raw_staging_bytes':max_frontier*128*4,'prefetch_workspace_bytes'";b="'frontier_raw_staging_bytes':max_frontier*128*4,'deferred_free_source_page_reserve_bytes':max_frontier*4096,'prefetch_workspace_bytes'";assert a in s;s=s.replace(a,b)
s=s.replace("'representation':'modeled compact deployment payload; not native FAISS memory; fixed capacities, fail on overflow'","'source_retention_semantics':'up to32 current-wave page allocations per active query remain alive after logical LRU eviction until fused gather+exact completes; no copy and no extra cache hits for new queries; duplicate physical refs conservatively budgeted separately','representation':'modeled compact deployment payload; not native FAISS memory; fixed capacities, fail on overflow'")
p.write_text(s)

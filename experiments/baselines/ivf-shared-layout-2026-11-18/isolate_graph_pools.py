from pathlib import Path
p=Path(__file__).resolve().parent/'gpu_full_resident_v3.py';s=p.read_text();s=s.replace('ledger=[]','ledger=[];private_pools=[]')
s=s.replace('pool_total=cp.get_default_memory_pool().total_bytes()))','pool_total=cp.get_default_memory_pool().total_bytes(),graph_pools_reserved=sum(p.total_bytes() for p in private_pools)))')
a=s.index(' fn=make_fn();');b=s.index('\n times=[]',a)
s=s[:a]+''' fn=make_fn();pool=cp.cuda.MemoryPool();private_pools.append(pool)
 # A graph records pointers, not Python ownership. Quarantine every captured scratch allocation.
 with cp.cuda.using_allocator(pool.malloc):
  warm=fn();cp.cuda.Device().synchronize();warm_scores=cp.asnumpy(warm[1]);assert np.isfinite(warm_scores).all() and (warm_scores>=0).all();stream=cp.cuda.Stream(non_blocking=True)
  with stream:stream.begin_capture();output=fn();graph=stream.end_capture()
''' + s[b:]
s=s.replace('selection_matches_gpu_score_lexsort=True','selection_matches_gpu_score_lexsort=True,selected_sha256=hashlib.sha256(got.tobytes()).hexdigest()')
s=s.replace("snap('after_sequence');obj=",'''for row,entry in zip(rows,prepared):assert hashlib.sha256(cp.asnumpy(entry[3][0]).tobytes()).hexdigest()==row['selected_sha256']
snap('after_sequence');obj=''' )
s=s.replace('memory snapshots not profilerpeak.','private pergraph allocator pools retained for pointerlifetime; ledger includes them. Memory snapshots not profilerpeak.')
p.write_text(s)

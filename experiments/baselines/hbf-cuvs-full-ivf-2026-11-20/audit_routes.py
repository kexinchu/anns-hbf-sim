from pathlib import Path
p=Path('/home/kec23008/hbf-cuvs-full-ivf-2026-11-20/bench.py');s=p.read_text().split("if __name__=='__main__':")[0].replace("libbridge.so","libbridge_audit.so").replace("index_audit.json","route_import_audit.json");exec(s)
bridge.audit_routes.argtypes=[C.c_void_p,C.c_void_p,C.c_void_p,C.c_int]
Q=cp.asarray(q);cr=cp.empty((2048,256),cp.uint32);fr=cp.empty((2048,256),cp.int64);dist=cp.empty((2048,256),cp.float32)
check(bridge.audit_routes(handle,ptr(Q),ptr(cr),2048));coarse.search_c(2048,faiss.cast_integer_to_float_ptr(ptr(Q)),256,faiss.cast_integer_to_float_ptr(ptr(dist)),faiss.cast_integer_to_idx_t_ptr(ptr(fr)));a=cp.asnumpy(cr);b=cp.asnumpy(fr)
same=np.all(np.sort(a,axis=1)==np.sort(b,axis=1),axis=1);assert np.all(same)
counts=np.bincount(a.ravel(),minlength=4096);pairs=int(sizes[a].sum());out=dict(route_query_set_agreement=float(same.mean()),query_list_pairs=int(a.size),vector_query_pairs=pairs,useful_flops=pairs*400,logical_vector_read_bytes_without_query_reuse=pairs*800,active_lists=int(np.count_nonzero(counts)),queries_per_list_mean=float(counts.mean()),queries_per_list_max=int(counts.max()),scope='Separate replay of official26.02 coarse GEMM and select_k compared to Faiss route; timed full-search implementation unchanged')
np.save(TARGET/'routes_cuvs_replay.npy',a);np.save(TARGET/'routes_faiss.npy',b);TARGET.joinpath('route_audit.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))

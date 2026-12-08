import pathlib,numpy as np,faiss,json,hashlib,time
root=pathlib.Path('/tmp/anns-cagra-closure-20261202');out=root/'block-pq';out.mkdir(exist_ok=False)
r=np.memmap('/home/kec23008/quake/data/sift/sift_base.fvecs',dtype='int32',mode='r');x=np.ascontiguousarray(r.reshape(-1,129)[:,1:].view('float32'))
ids=np.random.default_rng(240116).choice(len(x),65536,replace=False);faiss.omp_set_num_threads(4);pq=faiss.ProductQuantizer(128,16,8);pq.cp.niter=20;pq.cp.seed=240116
start=time.perf_counter();pq.train(x[ids]);codes=pq.compute_codes(x);cent=faiss.vector_to_array(pq.centroids).reshape(16,256,8)
np.save(out/'codes.npy',codes);np.save(out/'centroids.npy',cent);np.save(out/'train-ids.npy',ids)
(out/'pq-manifest.json').write_text(json.dumps({'faiss':faiss.__version__,'training_seconds':time.perf_counter()-start,'codes_bytes':codes.nbytes,'training_query_overlap':False,'codes_sha256':hashlib.sha256(codes.tobytes()).hexdigest()},indent=2));print('TRAINED',flush=True)

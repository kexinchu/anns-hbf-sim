import socket,os
assert socket.gethostname()=='kexin-server'
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import faiss,numpy as np,pathlib,json,time,hashlib
faiss.omp_set_num_threads(1);b=pathlib.Path('/data/bigann1b-gate');r=pathlib.Path('/home/kexin/ivf-shared-layout-2026-11-18/resident6');centers=np.load(b/'imi-centers.npz')['centers'];q=np.memmap(b/'query.bin','u1','r',offset=8,shape=(10000,128))[:2000].astype('f4');reference=np.load(r/'validation2000_routes.npz')['probes'];construction=[]
for rep in range(5):
 t=time.perf_counter_ns();miq=faiss.MultiIndexQuantizer(128,2,10);faiss.copy_array_to_vector(centers.ravel(),miq.pq.centroids);miq.is_trained=True;miq.ntotal=1<<20;construction.append((time.perf_counter_ns()-t)/1000)
D=np.empty((2000,317),'f4');I=np.empty((2000,317),'i8');miq.search_c(2000,faiss.swig_ptr(q),317,faiss.swig_ptr(D),faiss.swig_ptr(I));mapped=((I&1023)<<10)+(I>>10);same=np.all(np.sort(mapped,axis=1)==np.sort(reference,axis=1),axis=1);mismatches=[]
for qi in np.flatnonzero(~same):
 a=np.setdiff1d(reference[qi],mapped[qi]);c=np.setdiff1d(mapped[qi],reference[qi]);union=np.r_[a,c];x=q[qi].astype('f8');dist=((centers[0,union//1024].astype('f8')-x[:64])**2).sum(1)+((centers[1,union%1024].astype('f8')-x[64:])**2).sum(1);mismatches.append({'qid':int(qi),'frozen_only':a.tolist(),'native_only':c.tolist(),'symmetric_difference_exact64_distances':dist.tolist(),'distance_spread':float(np.ptp(dist))})
batch=[]
for rep in range(5):
 t=time.perf_counter_ns();miq.search_c(2000,faiss.swig_ptr(q),317,faiss.swig_ptr(D),faiss.swig_ptr(I));batch.append((time.perf_counter_ns()-t)/1000/2000)
d=np.empty((1,317),'f4');i=np.empty((1,317),'i8');dp,ip=faiss.swig_ptr(d),faiss.swig_ptr(i);pointers=[faiss.swig_ptr(q[j:j+1]) for j in range(2000)];perquery=[];wrapper=[]
for j in range(2000):
 t=time.perf_counter_ns();miq.search_c(1,pointers[j],317,dp,ip);perquery.append((time.perf_counter_ns()-t)/1000)
for j in range(2000):
 t=time.perf_counter_ns();miq.search(q[j:j+1],317);wrapper.append((time.perf_counter_ns()-t)/1000)
flush=np.zeros(128*1024*1024,'u1');ids=np.random.default_rng(20261118).permutation(2000)[:16];cold={}
for j in ids:
 values=[]
 for rep in range(7):
  flush+=1;t=time.perf_counter_ns();miq.search_c(1,pointers[j],317,dp,ip);values.append((time.perf_counter_ns()-t)/1000)
 cold[str(j)]=values
out={'scope':'Existing Faiss MultiIndexQuantizer using exactfrozen2x1024centers; validation-only, oneCPUthread; noquality/testaccess; timingsincludeC++internalwork; search_c removesPythonoutputallocation. 128MiB cacheflush is proxy, nothardwarecounterverifiedcold.','faiss_version':faiss.__version__,'centers_sha256':hashlib.sha256((b/'imi-centers.npz').read_bytes()).hexdigest(),'reference_route_sha256':hashlib.sha256((r/'validation2000_routes.npz').read_bytes()).hexdigest(),'queries':2000,'same_probe_set':int(same.sum()),'same_ordered_probes':int(np.all(mapped==reference,axis=1).sum()),'cell_id_conversion':'Faiss sub0 low10bits; frozen cellID=sub0*1024+sub1','mismatches':mismatches,'construction_us':construction,'batch_native_us_per_query':batch,'individual_native_us':perquery,'individual_wrapper_us':wrapper,'cache_flush_sample_us':cold,'summary':{'native_individual_mean_us':float(np.mean(perquery)),'native_individual_median_us':float(np.median(perquery)),'wrapper_mean_us':float(np.mean(wrapper)),'batch_mean_us_per_query':float(np.mean(batch)),'cache_flush_mean_query_median_us':float(np.mean([np.median(v) for v in cold.values()]))}}
(r/'native_miq_routing_audit.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:out[k] for k in ('same_probe_set','same_ordered_probes','mismatches','construction_us','summary')},indent=2))

"""Remote offline GT (manifest-sized corpus): FP32 top100, FP64 rerank/audit.
Never describes non-audited queries as exhaustive FP64. GPU stage requires an
explicit --run-offline-gpu flag and an externally scheduled idle GPU.
"""
import argparse,hashlib,json,os,socket,struct,subprocess,time,threading,ctypes
os.environ['NVIDIA_TF32_OVERRIDE']='0'  # Before any CUDA/Faiss import or initialization.
from pathlib import Path
assert socket.gethostname().split('.')[0] in ('cloudsys01','cloudsys02','kexin-server'),'REMOTE ONLY'
import numpy as np
SPLIT={'training':[0,4096],'calibration':[4096,4608],'test':[4608,8704]}
ORIGINAL_QUERY_SHA256='03f309697b65be79f8bfd11433691ad5339d18f425ab3b06835101c98e70d16b'
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def fbin(p):
    with p.open('rb') as f:n,d=struct.unpack('<II',f.read(8))
    assert p.stat().st_size==8+n*d*4
    return np.memmap(p,mode='r',offset=8,dtype='<f4',shape=(n,d))
def dump(p,x):p.write_text(json.dumps(x,indent=2))
def guard(gpu):
    uuid=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    lines=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True).splitlines()
    foreign=[s for s in lines if s.split(',')[0].strip()==uuid and int(s.split(',')[1])!=os.getpid()]
    if foreign:raise RuntimeError('GPU foreign context: '+str(foreign))
def device_used_bytes(gpu):
    return int(subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())*1024**2
def memory_monitor(gpu,stop,record):
    while not stop.wait(.25):
        try:record['sampled_total_device_peak_bytes']=max(record['sampled_total_device_peak_bytes'],device_used_bytes(gpu));record['samples']+=1
        except Exception as e:record['sampling_errors'].append(str(e))
def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['preflight','build','tie-audit'],required=True)
    p.add_argument('--base',type=Path,required=True);p.add_argument('--query',type=Path,required=True)
    p.add_argument('--dataset-manifest',type=Path,required=True);p.add_argument('--base-sha256',required=True);p.add_argument('--query-sha256',required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--gpu',type=int,default=1);p.add_argument('--run-offline-gpu',action='store_true')
    p.add_argument('--base-block',type=int,default=500000);p.add_argument('--query-block',type=int,default=128)
    p.add_argument('--audit-block',type=int,default=8192);p.add_argument('--boundary-tolerance',type=float,default=1e-5)
    p.add_argument('--expected-rows',type=int,default=32000000)
    a=p.parse_args();assert a.base_block>0 and a.query_block>0 and a.audit_block>0 and a.boundary_tolerance>=0
    a.base=a.base.resolve();a.query=a.query.resolve();a.dataset_manifest=a.dataset_manifest.resolve();a.out=a.out.resolve()
    source=json.loads(a.dataset_manifest.read_text());assert source.get('complete') is True,'Dataset ordering/source audit must complete first'
    base=fbin(a.base);query=fbin(a.query);assert source['rows']==a.expected_rows
    assert base.shape==(source['rows'],512) and query.shape==(10000,512)
    assert a.query_sha256==ORIGINAL_QUERY_SHA256,'The historical query10k bytes are mandatory'
    assert source['base_sha256']==a.base_sha256 and source['query_sha256']==a.query_sha256
    assert Path(source['base_path']).resolve()==a.base and Path(source['query_path']).resolve()==a.query
    assert sha(a.base)==a.base_sha256 and sha(a.query)==a.query_sha256,'Frozen source bytes changed'
    identity=dict(base=str(a.base),query=str(a.query),base_sha256=a.base_sha256,query_sha256=a.query_sha256,dataset_manifest=str(a.dataset_manifest),dataset_manifest_sha256=sha(a.dataset_manifest),N=len(base),D=512,split=SPLIT,query_rows=[0,8704],metric='raw squared L2, no normalization')
    if a.stage=='preflight':
        print(json.dumps(dict(passed=True,identity=identity,scope='CPU source-byte verification only; no GPU initialization'),indent=2));return
    if a.stage=='build':
        if not a.run_offline_gpu:raise RuntimeError('Explicit --run-offline-gpu required after scheduler authorization')
        guard(a.gpu);a.out.mkdir(parents=True,exist_ok=False);dump(a.out/'RUNNING.json',dict(identity=identity,complete=False))
        assert not os.environ.get('CUDA_VISIBLE_DEVICES'),'Physical GPU IDs require CUDA_VISIBLE_DEVICES unset'
        memory=dict(before_context_device_used_bytes=device_used_bytes(a.gpu),samples=0,sampling_errors=[],measurement='nvidia-smi device-used samples every250ms; sampled peak is a lower bound, not allocator-exact',scope='Offline GT build only; NOT serving footprint or2GiB-compliance evidence')
        cudart=ctypes.CDLL('/usr/local/cuda/lib64/libcudart.so')
        assert cudart.cudaSetDevice(a.gpu)==0 and cudart.cudaFree(ctypes.c_void_p(0))==0
        memory['after_context_device_used_bytes']=device_used_bytes(a.gpu)
        memory['context_delta_bytes']=memory['after_context_device_used_bytes']-memory['before_context_device_used_bytes']
        memory['sampled_total_device_peak_bytes']=memory['after_context_device_used_bytes']
        stop=threading.Event();monitor=threading.Thread(target=memory_monitor,args=(a.gpu,stop,memory),daemon=True);monitor.start()
        import faiss
        dump(a.out/'runtime.json',dict(faiss_path=faiss.__file__,faiss_version=faiss.__version__,faiss_shared_libraries={str(f):sha(f) for f in Path(faiss.__file__).parent.glob('*.so')},NVIDIA_TF32_OVERRIDE=os.environ['NVIDIA_TF32_OVERRIDE'],gpu_inventory=subprocess.check_output(['nvidia-smi','-i',str(a.gpu),'--query-gpu=name,uuid,driver_version,memory.total','--format=csv,noheader'],text=True).strip()))
        cfg=faiss.GpuIndexFlatConfig();cfg.device=a.gpu;cfg.useFloat16=False
        res=faiss.StandardGpuResources();res.setTempMemory(256*1024**2)
        Q=8704;K=100;best_d=np.full((Q,K),np.inf,dtype='f4');best_i=np.full((Q,K),-1,dtype='i8');t=time.time();blocks=[]
        for lo in range(0,len(base),a.base_block):
            guard(a.gpu);hi=min(lo+a.base_block,len(base));idx=faiss.GpuIndexFlatL2(res,512,cfg);idx.add(np.ascontiguousarray(base[lo:hi]))
            for qlo in range(0,Q,a.query_block):
                qhi=min(qlo+a.query_block,Q);d,ids=idx.search(np.ascontiguousarray(query[qlo:qhi]),K);ids=ids.astype('i8')+lo
                ds=np.concatenate([best_d[qlo:qhi],d],axis=1);ii=np.concatenate([best_i[qlo:qhi],ids],axis=1)
                order=np.lexsort((ii,ds),axis=1)[:,:K];best_d[qlo:qhi]=np.take_along_axis(ds,order,1);best_i[qlo:qhi]=np.take_along_axis(ii,order,1)
            del idx;blocks.append(dict(end=hi,seconds=time.time()-t));print(json.dumps(blocks[-1]),flush=True)
        assert np.all(best_i>=0) and np.all(best_i<len(base))
        assert all(len(np.unique(row))==K for row in best_i)
        ids10=np.empty((Q,10),dtype='i8');dist10=np.empty((Q,10),dtype='f8');margins=np.empty(Q,'f8')
        for qlo in range(0,Q,32):
            qhi=min(qlo+32,Q);ids=best_i[qlo:qhi];x=np.asarray(base[ids],dtype='f8');q=np.asarray(query[qlo:qhi],dtype='f8')
            d=np.sum((x-q[:,None,:])**2,axis=2);order=np.lexsort((ids,d),axis=1)
            ids10[qlo:qhi]=np.take_along_axis(ids,order[:,:10],1);dist10[qlo:qhi]=np.take_along_axis(d,order[:,:10],1)
            sorted_d=np.take_along_axis(d,order,1);margins[qlo:qhi]=sorted_d[:,-1]-sorted_d[:,9]
        flagged=np.flatnonzero(margins<=a.boundary_tolerance*np.maximum(1,dist10[:,9]))
        np.savez(a.out/'fp32_exhaustive_top100.npz',ids=best_i,distances=best_d)
        np.save(a.out/'candidate_fp64_top10_ids.npy',ids10);np.save(a.out/'candidate_fp64_top10_distances.npy',dist10)
        np.save(a.out/'tie_audit_query_rows.npy',flagged);np.save(a.out/'candidate_margin.npy',margins)
        stop.set();monitor.join();memory['sampled_total_device_peak_bytes']=max(memory['sampled_total_device_peak_bytes'],device_used_bytes(a.gpu))
        dump(a.out/'build_manifest.json',dict(complete=True,identity=identity,method='Exhaustive FP32 GPU Flat top100 with FP64 candidate-only rerank; NOT full-corpus FP64 exact',canonical_tie_rule='distance then global vector ID within available candidate set; FP32 top100 truncation may omit ties',strict_gt_ready=False,flagged_queries=len(flagged),boundary_tolerance=a.boundary_tolerance,offline_build=True,serve_budget_bytes=2*1024**3,build_memory_exempt_from_serve_budget=True,offline_gpu_memory=memory,NVIDIA_TF32_OVERRIDE=os.environ['NVIDIA_TF32_OVERRIDE'],faiss_version=faiss.__version__,gpu=a.gpu,base_block=a.base_block,query_block=a.query_block,seconds=time.time()-t,blocks=blocks,files={f.name:sha(f) for f in a.out.glob('*.np*')},script_sha256=sha(__file__)))
        return
    m=json.loads((a.out/'build_manifest.json').read_text());assert m['complete'] and m['identity']==identity
    for name,value in m['files'].items():assert sha(a.out/name)==value
    rows=np.load(a.out/'tie_audit_query_rows.npy');ids10=np.load(a.out/'candidate_fp64_top10_ids.npy');d10=np.load(a.out/'candidate_fp64_top10_distances.npy');t=time.time();audits=[]
    # Full-corpus direct FP64 scan only for flagged rows; never deduplicate vector IDs/content.
    for qi in rows:
        q=np.asarray(query[int(qi)],dtype='f8');best=[]
        for lo in range(0,len(base),a.audit_block):
            hi=min(lo+a.audit_block,len(base));x=np.asarray(base[lo:hi],dtype='f8');d=np.sum((x-q)**2,axis=1)
            ix=np.lexsort((np.arange(lo,hi),d))[:10];best.extend((float(d[j]),int(lo+j)) for j in ix);best.sort();best=best[:10]
        changed=not np.array_equal(ids10[qi],np.asarray([x[1] for x in best]))
        ids10[qi]=[x[1] for x in best];d10[qi]=[x[0] for x in best]
        audits.append(dict(query_row=int(qi),full_corpus_fp64=True,changed_ids=changed));print(json.dumps(audits[-1]),flush=True)
    np.save(a.out/'strict_gt_ids_8704.npy',ids10);np.save(a.out/'strict_gt_distances_8704.npy',d10)
    dump(a.out/'gt_manifest.json',dict(complete=True,identity=identity,strict_id_gt=True,full_corpus_fp64_all_queries=False,method='All rows: exhaustive FP32 top100 and FP64 candidate rerank. Flagged rows only: full-corpus direct FP64 scan and (distance,ID) tie ordering.',limitation='Unflagged rows are not full-FP64-certified; tolerance is an audit trigger, not a proven numerical error bound.',audited_rows=audits,build_manifest_sha256=sha(a.out/'build_manifest.json'),strict_gt_ids_sha256=sha(a.out/'strict_gt_ids_8704.npy'),strict_gt_distances_sha256=sha(a.out/'strict_gt_distances_8704.npy'),seconds=time.time()-t,script_sha256=sha(__file__)))
if __name__=='__main__':main()

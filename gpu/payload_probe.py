"""Effective dependent warp-load service calibration, not raw DRAM latency.
Counter permissions absent: cache labels are experimental treatments, not hit evidence.
"""
import pathlib,json,os,subprocess,argparse,hashlib
import numpy as np
import cupy as cp
p=argparse.ArgumentParser();p.add_argument('--reference',required=True);p.add_argument('--dataset',required=True);p.add_argument('--out',required=True);p.add_argument('--corrupt',action='store_true');p.add_argument('--smoke',action='store_true');a=p.parse_args()
r=pathlib.Path(a.reference);o=pathlib.Path(a.out);o.mkdir(parents=True,exist_ok=False);pr=json.loads((r/'protocol.json').read_text());uuid=os.environ['CUDA_VISIBLE_DEVICES']
apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True);assert not any(v.split(',')[0].strip()==uuid for v in apps.splitlines())
ids=[]
for qid in pr['qids'][:16]:
 d=json.loads((r/f'B2-128-{qid}.json').read_text());ids.extend(v for s in d['steps'] for v in s['new'])
ids=np.asarray(sorted(set(ids)),dtype='uint32');rng=np.random.default_rng(391);rng.shuffle(ids);ids=ids[:128];assert len(ids)==128
x=np.memmap(pathlib.Path(a.dataset)/'sift_base.fvecs',dtype='int32',mode='r').reshape(-1,129)[:,1:].view('float32');dx=cp.asarray(np.ascontiguousarray(x));di=cp.asarray(ids);repeat=cp.full(128,int(ids[0]),dtype='uint32');stamp=cp.empty(20,dtype='uint64');checksum=cp.empty(256,dtype='float32');trash=cp.ones(32*1024*1024,dtype='float32');trashout=cp.empty(256*256,dtype='float32')
source=pathlib.Path(__file__).with_suffix('.cu').read_text();k=cp.RawKernel(source,'payload',options=('--fmad=false',));k.max_dynamic_shared_size_bytes=66048;evict=cp.RawKernel(source,'evict');s=cp.cuda.Stream(non_blocking=True);cp.cuda.runtime.deviceSynchronize()
if a.corrupt:
 dx+=1;cp.cuda.runtime.deviceSynchronize()
def launch(n,w,mode,selected,slot=3):
 with s:k((1,),(w*32,),(dx,selected,np.int32(n),np.int32(mode),stamp[slot*5:(slot+1)*5],checksum),shared_mem=66048)
def flush():
 with s:evict((256,),(256,),(trash,trashout,np.int32(trash.size)))
rows=[]
# Parameters only fit on warps=1 and n in {16,32,64,128}; all others are validation.
for w in ([1,4,8] if a.smoke else [1,2,4,8]):
 for n in ([0,1,128] if a.smoke else [0,1,3,7,16,24,32,48,64,96,128]):
  for treatment,mode,selected in [('store_only',1,di),('same_row',0,repeat),('warm_scatter',0,di),('evicted_scatter',0,di)]:
   values=[];raw=[]
   for rep in range(5):
    for warm in range(3):launch(n,w,mode,selected,warm)
    if treatment=='evicted_scatter':flush()
    launch(n,w,mode,selected);s.synchronize();stamps=stamp.get().reshape(4,5).tolist();timing=stamps[3];assert timing[2]>0 and timing[3]>=100000
    values.append(timing[1]*timing[3]/timing[2]);raw.append(dict(measured=timing,warmup_smid=[v[4] for v in stamps[:3]]))
    result=checksum.get()[:w*32].sum(dtype='float64');expect=0. if mode else float(x[(np.full(n,int(ids[0])) if treatment=='same_row' else ids[:n])].sum(dtype='float64'))
    assert result==expect,(w,n,treatment,result,expect)
   rows.append(dict(warps=w,n=n,treatment=treatment,ns=values,raw_global_cycles_conversion=raw,median_ns=float(np.median(values)),split='fit' if w==1 and n in [0,16,32,64,128] else 'validation'))
 print('warps',w,'done',flush=True)
prop=cp.cuda.runtime.getDeviceProperties(0);meta={k:(v.decode() if isinstance(v,bytes) else v) for k,v in prop.items() if k in ['name','major','minor','l2CacheSize','clockRate','memoryClockRate','multiProcessorCount','sharedMemPerMultiprocessor']}
(o/'protocol.json').write_text(json.dumps(dict(schema='payload-probe-v3-smid-diagnostic',timing='clock64 payload cycles converted by same-invocation 2^20-cycle globaltimer interval; conversion outside payload; no claim of zero frequency drift',complete=not a.smoke,checksum_checks=len(rows)*5,gpu_uuid=uuid,training_query_ids=pr['qids'][:16],training_ids=ids.tolist(),fit_warps=1,fit_n=[0,16,32,64,128],validation='all remaining treatments/scales/warp counts',device=meta,cache_treatments_are_hit_guarantees=False,eviction='128MiB read sweep; no counter confirmation',source_sha256=hashlib.sha256(source.encode()).hexdigest(),kernel_attributes=k.attributes),indent=2))
(o/'samples.json').write_text(json.dumps(rows));print('PASS checksums',len(rows)*5,flush=True)

"""Existing-validation native producer audit. No fresh confirmation. Build gates first."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import argparse,gc,hashlib,json,socket,time
from pathlib import Path
assert socket.gethostname()=='kexin-server'
p=argparse.ArgumentParser();p.add_argument('--bits',type=int,choices=[6,8],required=True);p.add_argument('--qids',default='1793,111');p.add_argument('--widths',default='20000');p.add_argument('--workspace-cap-mib',type=int);p.add_argument('--repeats',type=int,default=5);p.add_argument('--tag',required=True);p.add_argument('--method',choices=['custom','cuvs'],required=True);p.add_argument('--phase',choices=['interface','sample64','stress'],default='interface');p.add_argument('--manifest',required=True);p.add_argument('--driver-reserve-mib',type=int,default=8);p.add_argument('--rmm-limit-mib',type=int,default=0);a=p.parse_args();ROOT=Path(__file__).resolve().parent;O=ROOT/'resident6';B=Path('/data/bigann1b-gate');bits=a.bits
membership=json.loads(Path(a.manifest).read_text())
assert hashlib.sha256(Path(a.manifest).read_bytes()).hexdigest()=='3e23745508090c364f3852081120fea51738619e088c5fde8b5425c985bb1020','independently frozen membership mismatch'
assert membership['seed']==20261121 and len(membership['uniform_query_ids'])==64 and len(set(membership['uniform_query_ids']))==64
assert membership['stress_query_ids']==[111,1793,1572]
assert a.workspace_cap_mib is None and a.driver_reserve_mib>=1
assert (a.method=='custom' and a.rmm_limit_mib==0) or (a.method=='cuvs' and a.rmm_limit_mib>0)
a.qids=','.join(map(str,[1793,111] if a.phase=='interface' else membership['uniform_query_ids'] if a.phase=='sample64' else membership['stress_query_ids']))
# Do not import GPU modules, map/read code outputs, or execute any query before both gates.
index=O if bits==6 else ROOT/'resident8';complete_path=index/f'full_pq8x{bits}_complete.json';audit_path=index/f'full{bits}_complete_audit.json'
assert complete_path.is_file() and audit_path.is_file(),'complete and independent audit gates required'
complete=json.loads(complete_path.read_text());audit=json.loads(audit_path.read_text());assert complete.get('complete') is True and audit.get('exact_parity') is True and audit.get('immutable_sources_pass') is True,'build/audit not qualified';hashes=audit['file_sha256'];paths=[index/f'full_pq8x{bits}_file{d}.bin' for d in (0,1)];assert all(p.name in hashes for p in paths)
assert complete.get('vectors_done')==complete.get('expected_vectors')==1000000000 and audit.get('sampled_cells')==256,'full1B scope/audit mismatch'
import numpy as np,cupy as cp
from adaptive_native_producer import ResidentProducer
from ordinary_serving import OrdinaryServing
if a.method=='cuvs':
 from cuvs_native_producer import GATHER,LIB
 GATHER.compile()
qids=[int(q) for q in a.qids.split(',')];widths=[int(k) for k in a.widths.split(',')];assert all(0<=q<2000 for q in qids) and len(set(qids))==len(qids);assert all(0<k<=(50000 if bits==6 else 20000) for k in widths)
layout=np.load(B/'imi-layout.npz');counts=layout['counts'];offsets=layout['offsets'];starts=[np.r_[0,np.cumsum(counts[d::2])] for d in (0,1)];centers=np.load(B/'imi-centers.npz')['centers'];norm=(centers**2).sum(2);bookpath=O/'pq8x6_centroids_canonical.npy' if bits==6 else O/'pq8bit/centroids_canonical.npy';books=np.load(bookpath).reshape(8,1<<bits,16)
assert int(counts.sum())==1000000000
def sha(x):return hashlib.sha256(x.tobytes()).hexdigest()
def filehash(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if bits==6:assert sha(books)==json.loads((O/'pq_lifetime_audit.json').read_text())['reference_sha256']
else:assert sha(books)=='4fc468ad8a25aa7750226be721dce08930a9fb79fcaee5755fb93f29d1db8ef6'
faiss_book=O/'pq8x6.faiss' if bits==6 else O/'pq8bit/pq8x8.faiss'
assert filehash(B/'imi-layout.npz')==complete['layout_sha256'],'layout does not match encoded files'
assert filehash(B/'imi-centers.npz')==complete['centers_sha256'],'centers do not match encoded files'
assert filehash(faiss_book)==complete['codebook_sha256'],'codebook does not match encoded files'
route_path=O/'validation2000_routes.npz';frozen_routes=np.load(route_path);route_index={int(q):i for i,q in enumerate(frozen_routes['query_ids'])}
input_paths=[*paths,bookpath,faiss_book,B/'imi-layout.npz',B/'imi-centers.npz',B/'query.bin',complete_path,audit_path,route_path]
def input_provenance():return {str(p):dict(bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in input_paths}
provenance=input_provenance()
D=index/('ordinary_serving_'+a.tag)
assert not D.exists(),'fresh output directory required; preserve prior attempts'
D.mkdir()
sourcehash={name:filehash(ROOT/name) for name in ('adaptive_native_producer.py','ordinary_serving.py','cuvs_native_producer.py',Path(__file__).name,'bounded_select.py','tiled_select.py','radix_select.py')};config=dict(bits=bits,qids=qids,widths=widths,budget_cap_mib=a.workspace_cap_mib,source_hashes=sourcehash,complete_sha256=filehash(complete_path),audit_sha256=filehash(audit_path),book_sha256=sha(books),scope='Existingvalidation diagnostic; actualfullcorpusGPU residency. Rawrecord/distance/index staging allocated but rawrefinement/overlap unexecuted. Forced6Bbudget is interface control, notbest6Bpath. No freshconfirmation orE2E.')
config.update(file_provenance=provenance,frozen_routes_sha256=filehash(route_path),layout_sha256=filehash(B/'imi-layout.npz'),centers_sha256=filehash(B/'imi-centers.npz'),scope='Actual full-corpus producer on existing validation queries; forced workspace only when cap supplied. Raw staging allocated, not executed. No fresh confirmation, timing-sample quality qualification or E2E claim.',positions_hash_dtype='little-endian int32 for main and sequence')

assert widths==([50000] if bits==6 else [20000])
assert not (D/'results.json').exists(),'immutable result destination'
config.update(method=a.method,phase=a.phase,manifest_sha256=filehash(Path(a.manifest)),driver_reserve_bytes=a.driver_reserve_mib*1024**2,rmm_limit_bytes=a.rmm_limit_mib*1024**2,scope='Ordinary single-flight reused workspace; already-routed CPU input through GPU candidate-ready wall, dynamic prepare/control included; diagnostic CPU exports excluded; no graph cache or HBF frontend/E2E claim')
device=cp.cuda.runtime.getDeviceProperties(0)
config['environment']=dict(cupy=cp.__version__,cuda_runtime=int(cp.cuda.runtime.runtimeGetVersion()),cuda_driver=int(cp.cuda.runtime.driverGetVersion()),device_name=device['name'].decode(),device_total_bytes=int(device['totalGlobalMem']))
if a.method=='cuvs':config.update(cuvs_library=str(LIB),cuvs_library_sha256=filehash(LIB))
def cpu_scores(q,cells,ends):
 result=np.empty(int(ends[-1]),'f4')
 for j,c0 in enumerate(cells):
  c=int(c0);size=int(counts[c]);residual=(q-np.r_[centers[0,c//1024],centers[1,c%1024]]).reshape(8,16);table=np.zeros((8,1<<bits),'f4')
  for d in range(16):delta=books[:,:,d]-residual[:,d,None];table+=delta*delta
  with open(paths[c%2],'rb') as f:f.seek(int(starts[c%2][c//2])*bits);code=np.fromfile(f,dtype='u1',count=size*bits).reshape(size,bits)
  score=np.zeros(size,'f4')
  for sub in range(8):
   bit=sub*bits;byte=bit//8;shift=bit%8;label=code[:,byte].astype('u2')>>shift
   if shift+bits>8:label|=code[:,byte+1].astype('u2')<<(8-shift)
   score+=table[sub,label&((1<<bits)-1)]
  result[ends[j]:ends[j+1]]=score
 return result

assert filehash(route_path)==membership['bindings']['routes_sha256']
assert a.method=='cuvs','separate arbitrary-boundary-tie library diagnostic only'
host_cases={};score_references={}
for qi in set(qids+[1793,111]):
 with open(B/'query.bin','rb') as f:f.seek(8+qi*128);q=np.fromfile(f,'u1',128).astype('f4')
 ri=route_index[qi];cells=frozen_routes['probes'][ri].astype('i8').copy();ends=np.r_[0,np.cumsum(counts[cells])]
 if bits==8:
  ref=membership['references'][str(qi)];path=Path(ref['npz_path']);assert filehash(path)==ref['npz_sha256']
  z=np.load(path);expected=np.sort(z['positions']).astype('i4');assert np.array_equal(z['cells'],cells) and np.array_equal(z['ends'],ends)
  assert sha(expected)==ref['positions_i32_sha256']
 else:
  scores=cpu_scores(q,cells,ends)
  if qi in (1793,111):
   prior=json.loads((O/'adaptive_native_qualified6_v2/results.json').read_text());assert sha(scores)==next(x['scores_sha256'] for x in prior['rows'] if x['qid']==qi)
  expected=np.sort(np.lexsort((np.arange(len(scores)),scores))[:50000]).astype('i4')
 if bits==8:scores=cpu_scores(q,cells,ends)
 literal_expected=np.sort(np.lexsort((np.arange(len(scores)),scores))[:widths[0]]).astype('i4')
 assert np.array_equal(literal_expected,expected),'literal native CPU contract does not reproduce frozen reference set'
 if bits==8 and qi in (1793,111):
  prior=json.loads((ROOT/'resident8/adaptive_native_actual8_v1/results.json').read_text());assert sha(scores)==next(x['scores_sha256'] for x in prior['rows'] if x['qid']==qi)
 scorepath=D/f'cpu_native_scores_q{qi}.npy';np.save(scorepath,scores)
 threshold=float(scores[expected].max())
 score_references[qi]=dict(path=str(scorepath),sha256=sha(scores),file_sha256=filehash(scorepath),threshold=threshold,strict_less_count=int((scores<threshold).sum()))
 del scores
 assert len(expected)==widths[0] and int(ends[-1])>=widths[0]
 host_cases[qi]=(cells,q,ends,expected)
config.update(selection_validation='uniqueK/range, native selected score bits equal literal CPU scores, allstrictlybelow kth retained, thresholdonly set differences; arbitrary ADC boundary ties accepted',quality_status='must audit actual native outputs with exact raw original-ID ties; no inherited full2000 qualification',cpu_score_references=score_references)
score_maps={qi:np.load(info['path'],mmap_mode='r') for qi,info in score_references.items()}
def validate_native(serving,qi,expected):
 ids=cp.asnumpy(serving.output,stream=producer.stream).astype('i8')
 values=cp.asnumpy(serving.w.selector.values,stream=producer.stream)
 scores=score_maps[qi];info=score_references[qi];k=widths[0]
 assert len(ids)==k and len(np.unique(ids))==k and np.all((ids>=0)&(ids<len(scores)))
 assert np.array_equal(values.view('u4'),scores[ids].view('u4')),'native selected score bits differ'
 assert np.all(values<=info['threshold']) and int((values<info['threshold']).sum())==info['strict_less_count'],'not an exact topR threshold set'
 got=np.sort(ids).astype('i4');missing=np.setdiff1d(expected,got);added=np.setdiff1d(got,expected)
 assert np.all(scores[missing]==info['threshold']) and np.all(scores[added]==info['threshold'])
 return got,dict(native_selected_score_bits_equal=True,unique_k_and_range=True,all_strictly_lower_retained=True,threshold_only_differences=True,boundary_replacements=len(added),threshold=info['threshold'])
assert not (D/'startup.json').exists(),'immutable diagnostic destination'
(D/'startup.json').write_text(json.dumps(config,indent=2))
producer=ResidentProducer(bits,paths,books,counts,starts,centers,max_r=widths[0],reserve_bytes=a.driver_reserve_mib*1024**2,expected_file_sha=hashes)
serving=None;accounting=dict(events=[])
def snapshot(stage):
 producer.snap(stage);event=dict(producer.ledger[-1])
 if serving is not None:event['arena']=serving.memory()
 if a.method=='cuvs':
  import rmm
  mr=rmm.mr.get_current_device_resource()
  if hasattr(mr,'allocation_counts'):
   c=mr.allocation_counts;event['rmm']={name:int(getattr(c,name)) for name in ('current_bytes','peak_bytes','current_count','peak_count','total_bytes','total_count')}
 accounting['events'].append(event);accounting['ledger']=producer.ledger
 (D/'accounting.json').write_text(json.dumps(accounting,indent=2))
rows=[];begin=cp.cuda.Event();end=cp.cuda.Event()
try:
 snapshot('before_persistent_arena')
 serving=OrdinaryServing(producer,widths[0],a.method,a.rmm_limit_mib*1024**2)
 snapshot('after_persistent_arena')
 # Explicit startup-only warmup of library kernels/resources. Nothing is captured.
 for qi in (1793,111):
  snapshot(f'before_startup_q{qi}')
  cells,q,ends,expected=host_cases[qi];serving.run(cells,q);producer.stream.synchronize()
  validate_native(serving,qi,expected)
  snapshot(f'after_startup_q{qi}')
 producer.snap('after_startup_warmup');startup_memory=serving.memory()
 # Ascending/reverse sequence provides different previous-query shapes. sample64
 # preserves the independent random membership/order and reports passes separately.
 order=sorted(qids,key=lambda x:int(host_cases[x][2][-1])) if a.phase=='interface' else qids
 for repeat in range(a.repeats):
  sequence=order if repeat%2==0 else list(reversed(order))
  for qi in sequence:
   cells,q,ends,expected=host_cases[qi]
   timing=serving.measure(cells,q,begin,end)
   got,validity=validate_native(serving,qi,expected);equal=np.array_equal(got,expected)
   np.savez_compressed(D/f'q{qi}_pass{repeat}.npz',positions=got,cells=cells,ends=ends,query_id=qi)
   row=dict(qid=qi,repeat=repeat,positions_i32_sha256=sha(got),reference_positions_sha256=sha(expected),candidate_set_equal=bool(equal),**validity,**timing)
   rows.append(row);print(json.dumps(row),flush=True)
 memory=serving.memory();snapshot('ordinary_terminal_before_release')
except Exception as exc:
 import traceback
 accounting['failure']=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
 try:snapshot('failure_before_cleanup')
 except Exception as secondary:accounting['snapshot_error']=repr(secondary)
 raise
finally:
 (D/'accounting.json').write_text(json.dumps(accounting,indent=2))
 if serving is not None:serving.close()
assert input_provenance()==provenance and sourcehash=={name:filehash(ROOT/name) for name in sourcehash}
assert filehash(Path(a.manifest))==config['manifest_sha256']
for info in score_references.values():assert filehash(Path(info['path']))==info['file_sha256'],'CPU score reference changed during run'
if a.method=='cuvs':assert filehash(LIB)==config['cuvs_library_sha256'],'cuVS library changed during run'
if bits==8:
 for qi in host_cases:
  ref=membership['references'][str(qi)];assert filehash(Path(ref['npz_path']))==ref['npz_sha256'],'native reference changed during run'
result=dict(complete=True,config=config,rows=rows,startup_memory=startup_memory,terminal_memory=memory,ledger=producer.ledger,actual_corpus_gpu_bytes=sum(x.nbytes for x in producer.dev),actual_file_sha256=producer.actual_file_sha,endpoint='selected positions ready on GPU; CPU export/validation only diagnostic outside timers',startup='code load/hash, compilation, one persistent arena/resource, two-known-query library warmup excluded; no perquery capture or allocation',cuda_interval_scope='event interval encloses host prepare/dispatch gaps; not sum of kernel times',population='uniform64 only when phase=sample64; interface and stress never pooled into population estimate')
(D/'results.json').write_text(json.dumps(result,indent=2));print('COMPLETE',flush=True)


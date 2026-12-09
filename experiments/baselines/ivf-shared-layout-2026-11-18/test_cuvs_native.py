"""Existing-validation native producer audit. No fresh confirmation. Build gates first."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import argparse,gc,hashlib,json,socket,time
from pathlib import Path
assert socket.gethostname()=='kexin-server'
p=argparse.ArgumentParser();p.add_argument('--bits',type=int,choices=[6,8],required=True);p.add_argument('--qids',default='1793,111');p.add_argument('--widths',default='20000');p.add_argument('--workspace-cap-mib',type=int);p.add_argument('--repeats',type=int,default=5);p.add_argument('--driver-reserve-mib',type=int,default=8);p.add_argument('--rmm-reserve-mib',type=int,default=16);p.add_argument('--tag',required=True);a=p.parse_args();ROOT=Path(__file__).resolve().parent;O=ROOT/'resident6';B=Path('/data/bigann1b-gate');bits=a.bits
# Do not import GPU modules, map/read code outputs, or execute any query before both gates.
index=O if bits==6 else ROOT/'resident8';complete_path=index/f'full_pq8x{bits}_complete.json';audit_path=index/f'full{bits}_complete_audit.json'
assert complete_path.is_file() and audit_path.is_file(),'complete and independent audit gates required'
complete=json.loads(complete_path.read_text());audit=json.loads(audit_path.read_text());assert complete.get('complete') is True and audit.get('exact_parity') is True and audit.get('immutable_sources_pass') is True,'build/audit not qualified';hashes=audit['file_sha256'];paths=[index/f'full_pq8x{bits}_file{d}.bin' for d in (0,1)];assert all(p.name in hashes for p in paths)
assert complete.get('vectors_done')==complete.get('expected_vectors')==1000000000 and audit.get('sampled_cells')==256,'full1B scope/audit mismatch'
import numpy as np,cupy as cp
from adaptive_native_producer import ResidentProducer
from cuvs_native_producer import CuvsPlan,workspace_bytes,GATHER,LIB
import rmm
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
assert qids==[1793,111] and widths==([50000] if bits==6 else [20000]),'two-query diagnostic only'
assert a.workspace_cap_mib is None,'workspace-cap override unsupported; use explicit driver/RMM reserves'
D=index/('cuvs_native_'+a.tag);D.mkdir(exist_ok=True);sourcehash={name:filehash(ROOT/name) for name in ('adaptive_native_producer.py','cuvs_native_producer.py',Path(__file__).name,'bounded_select.py','tiled_select.py','radix_select.py')};config=dict(bits=bits,qids=qids,widths=widths,budget_cap_mib=a.workspace_cap_mib,source_hashes=sourcehash,complete_sha256=filehash(complete_path),audit_sha256=filehash(audit_path),book_sha256=sha(books),scope='Existingvalidation diagnostic; actualfullcorpusGPU residency. Rawrecord/distance/index staging allocated but rawrefinement/overlap unexecuted. Forced6Bbudget is interface control, notbest6Bpath. No freshconfirmation orE2E.')
config.update(file_provenance=provenance,frozen_routes_sha256=filehash(route_path),layout_sha256=filehash(B/'imi-layout.npz'),centers_sha256=filehash(B/'imi-centers.npz'),scope='Actual full-corpus producer on existing validation queries; forced workspace only when cap supplied. Raw staging allocated, not executed. No fresh confirmation, timing-sample quality qualification or E2E claim.',positions_hash_dtype='little-endian int32 for main and sequence')
assert not (D/'results.json').exists(),'immutable result destination'
GATHER.compile()
config.update(selector='cuVS arbitrary ADC boundary ties; separate raw original-ID rerank required',graph_capture=False,rmm_reserve_bytes=a.rmm_reserve_mib*1024**2,driver_reserve_bytes=a.driver_reserve_mib*1024**2,cuvs_library_sha256=filehash(LIB))
producer=ResidentProducer(bits,paths,books,counts,starts,centers,max_r=max(widths),reserve_bytes=a.driver_reserve_mib*1024**2,expected_file_sha=hashes);rows=[];host_queries={};best_defaults={}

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

original_mr=rmm.mr.get_current_device_resource()
for qi in qids:
 with open(B/'query.bin','rb') as f:f.seek(8+qi*128);q=np.fromfile(f,'u1',128).astype('f4')
 ds=[norm[h]-2*centers[h]@q[h*64:h*64+64] for h in (0,1)];cells=np.argpartition((ds[0][:,None]+ds[1][None,:]).ravel(),316)[:317];ends=np.r_[0,np.cumsum(counts[cells])]
 assert np.array_equal(cells,frozen_routes['probes'][route_index[qi]]) and int(ends[-1])==int(frozen_routes['sizes'][route_index[qi]])
 reference=cpu_scores(q,cells,ends);producer.prepare(cells,q)
 oldpath=ROOT/('resident6/adaptive_native_qualified6_v2/results.json' if bits==6 else 'resident8/adaptive_native_actual8_v1/results.json')
 old=json.loads(oldpath.read_text());assert sha(reference)==next(row['scores_sha256'] for row in old['rows'] if row['qid']==qi)
 for requested in widths:
  k=min(requested,len(reference));producer.resize_raw_staging(k);reserve=a.rmm_reserve_mib*1024**2
  assert reserve>0 and a.driver_reserve_mib>=1
  budget=producer.available()-reserve;plans=[]
  if workspace_bytes(len(reference),k)<=budget:plans.append(None)
  tile=1
  while tile<k:tile*=2
  tiles=[]
  while tile<=len(reference):
   if workspace_bytes(len(reference),k,tile)<=budget:tiles.append(tile)
   tile*=2
  plans+=tiles[-3:];assert plans,'no legal score/output/RMM/raw-staging plan'
  for tile in plans:
   # Statistics measures all RMM calls. A hard limiting upstream resource bounds
   # transient usage rather than treating a post-run peak check as protection.
   limited=rmm.mr.LimitingResourceAdaptor(original_mr,reserve)
   stats=rmm.mr.StatisticsResourceAdaptor(limited);rmm.mr.set_current_device_resource(stats)
   execution=None
   try:
    execution=CuvsPlan(producer,k,tile);producer.snap(f'q{qi}_tile{tile}_allocated')
    warm=execution.run(reference);trials=[];sets=[]
    for repeat in range(a.repeats):
     begin=cp.cuda.Event();end=cp.cuda.Event();wall=time.perf_counter()
     with producer.stream:begin.record();execution.run();end.record()
     end.synchronize();wall_ms=(time.perf_counter()-wall)*1000
     selected=execution.check(reference);sets.append(selected)
     trials.append(dict(cuda_ms=float(cp.cuda.get_elapsed_time(begin,end)),wall_ms=wall_ms,positions_sha256=sha(selected)))
     j=np.searchsorted(ends,selected,side='right')-1;c=cells[j].astype('i8');addresses=(c%2)*(1<<50)+offsets[c].astype('i8')*4096+(selected.astype('i8')-ends[j])*132
     np.savez_compressed(D/f'q{qi}_r{k}_tile{tile}_repeat{repeat}.npz',positions=selected,raw_addresses=addresses,cells=cells,ends=ends,query_id=qi)
    counters=stats.allocation_counts;peak=int(counters.peak_bytes);assert peak<=reserve
    row=dict(qid=qi,k=k,n=len(reference),tile=tile,scores_sha256=sha(reference),score_bits_and_prefix_threshold_checks=True,workspace_bytes=workspace_bytes(len(reference),k,tile),raw_staging_bytes=144*k,rmm_reserved_limit=reserve,rmm_peak_bytes=peak,rmm_current_bytes=int(counters.current_bytes),timings=trials,median_cuda_ms=float(np.median([x['cuda_ms'] for x in trials])),median_wall_ms=float(np.median([x['wall_ms'] for x in trials])),same_set_across_repeats=all(np.array_equal(sets[0],x) for x in sets),strict_tie_reference_differences=[int(k-len(np.intersect1d(x,np.lexsort((np.arange(len(reference)),reference))[:k]))) for x in sets])
    rows.append(row);print(json.dumps(row),flush=True)
   finally:
    if execution is not None:execution.close()
    del execution;gc.collect();cp.get_default_memory_pool().free_all_blocks();rmm.mr.set_current_device_resource(original_mr)
   producer.snap(f'q{qi}_tile{tile}_released')
assert input_provenance()==provenance and sourcehash=={name:filehash(ROOT/name) for name in sourcehash}
(D/'results.json').write_text(json.dumps(dict(config=config,rows=rows,complete=True,actual_corpus_gpu_bytes=sum(x.nbytes for x in producer.dev),actual_file_sha256=producer.actual_file_sha,ledger=producer.ledger,scope='Ordinary warm complete GPU producer launches including API/control; no graph capture, raw staging allocated not executed; arbitrary ADC tie policy requires separate quality gate'),indent=2))
print('COMPLETE',flush=True)


"""Existing-validation native producer audit. No fresh confirmation. Build gates first."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import argparse,gc,hashlib,json,socket,time
from pathlib import Path
assert socket.gethostname()=='kexin-server'
p=argparse.ArgumentParser();p.add_argument('--bits',type=int,choices=[6,8],required=True);p.add_argument('--qids',default='1793,111');p.add_argument('--widths',default='20000');p.add_argument('--workspace-cap-mib',type=int);p.add_argument('--repeats',type=int,default=5);p.add_argument('--tag',required=True);a=p.parse_args();ROOT=Path(__file__).resolve().parent;O=ROOT/'resident6';B=Path('/data/bigann1b-gate');bits=a.bits
# Do not import GPU modules, map/read code outputs, or execute any query before both gates.
index=O if bits==6 else ROOT/'resident8';complete_path=index/f'full_pq8x{bits}_complete.json';audit_path=index/f'full{bits}_complete_audit.json'
assert complete_path.is_file() and audit_path.is_file(),'complete and independent audit gates required'
complete=json.loads(complete_path.read_text());audit=json.loads(audit_path.read_text());assert complete.get('complete') is True and audit.get('exact_parity') is True and audit.get('immutable_sources_pass') is True,'build/audit not qualified';hashes=audit['file_sha256'];paths=[index/f'full_pq8x{bits}_file{d}.bin' for d in (0,1)];assert all(p.name in hashes for p in paths)
assert complete.get('vectors_done')==complete.get('expected_vectors')==1000000000 and audit.get('sampled_cells')==256,'full1B scope/audit mismatch'
import numpy as np,cupy as cp
from adaptive_native_producer import ResidentProducer,full_bytes,tile_bytes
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
D=index/('adaptive_native_'+a.tag);D.mkdir(exist_ok=True);sourcehash={name:filehash(ROOT/name) for name in ('adaptive_native_producer.py',Path(__file__).name,'bounded_select.py','tiled_select.py','radix_select.py')};config=dict(bits=bits,qids=qids,widths=widths,budget_cap_mib=a.workspace_cap_mib,source_hashes=sourcehash,complete_sha256=filehash(complete_path),audit_sha256=filehash(audit_path),book_sha256=sha(books),scope='Existingvalidation diagnostic; actualfullcorpusGPU residency. Rawrecord/distance/index staging allocated but rawrefinement/overlap unexecuted. Forced6Bbudget is interface control, notbest6Bpath. No freshconfirmation orE2E.')
config.update(file_provenance=provenance,frozen_routes_sha256=filehash(route_path),layout_sha256=filehash(B/'imi-layout.npz'),centers_sha256=filehash(B/'imi-centers.npz'),scope='Actual full-corpus producer on existing validation queries; forced workspace only when cap supplied. Raw staging allocated, not executed. No fresh confirmation, timing-sample quality qualification or E2E claim.',positions_hash_dtype='little-endian int32 for main and sequence')
producer=ResidentProducer(bits,paths,books,counts,starts,centers,max_r=max(widths),expected_file_sha=hashes);rows=[];host_queries={};best_defaults={}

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

def release(execution):
 execution.p.stream.synchronize();execution.graphs.clear();execution.query_graph=None

def timed(execution,reference):
 p=producer;s=p.stream;times=[]
 for repeat in range(a.repeats):
  begin=cp.cuda.Event();end=cp.cuda.Event();wall=time.perf_counter();begin.record(s);execution.query_graph.launch(s);end.record(s);end.synchronize();wall_ms=(time.perf_counter()-wall)*1000
  out=execution.w.out if execution.plan['kind']=='full' else execution.w.ids;got=cp.asnumpy(out,stream=s);assert np.array_equal(np.sort(got),reference);assert sha(np.sort(got).astype('<i4'))==sha(reference.astype('<i4'))
  times.append(dict(cuda_ms=float(cp.cuda.get_elapsed_time(begin,end)),launch_to_completion_wall_ms=wall_ms))
 return times

for qi in qids:
 with open(B/'query.bin','rb') as f:f.seek(8+qi*128);q=np.fromfile(f,'u1',128).astype('f4')
 ds=[norm[h]-2*centers[h]@q[h*64:h*64+64] for h in (0,1)];cells=np.argpartition((ds[0][:,None]+ds[1][None,:]).ravel(),316)[:317];ends=np.r_[0,np.cumsum(counts[cells])];reference=cpu_scores(q,cells,ends);host_queries[qi]=(cells,q,ends,reference);producer.prepare(cells,q)
 assert np.array_equal(cells,frozen_routes['probes'][route_index[qi]]) and int(ends[-1])==int(frozen_routes['sizes'][route_index[qi]]),'frozen route/order mismatch'
 # Exact compact-metadata compatibility against existing native V6 hash when available.
 if bits==6 and qi==1793:
  old=json.loads((O/'gpu_full_resident_qualified16_6b_r50000.json').read_text());assert sha(reference)==next(r['scores_sha256'] for r in old['rows'] if r['qid']==qi)
 for requested in widths:
  k=min(requested,len(reference));producer.resize_raw_staging(k);plans=producer.plans(k,None if a.workspace_cap_mib is None else a.workspace_cap_mib*1024**2);assert plans,'no legal workspace fits';default=next((p for p in plans if p['kind']=='full'),plans[-1]);best_defaults[(qi,requested)]=default;expected=np.sort(np.lexsort((np.arange(len(reference)),reference))[:k]).astype('i4');trials=[]
  for plan in plans:
   execution=producer.allocate(plan);execution.capture();producer.snap(f'q{qi}_r{requested}_{plan["kind"]}_{plan["tile"]}_captured')
   warm=execution.execute(validate=True,reference=reference,captured=False);graph=execution.execute(validate=True,reference=reference,captured=True);assert np.array_equal(warm['scores'],graph['scores']);assert np.array_equal(warm['positions'],graph['positions']);assert np.array_equal(graph['positions'],expected)
   times=timed(execution,expected)
   # Whole-query graph outputs are rechecked against CPU scores, beyond phase graph parity.
   if plan['kind']=='full':assert np.array_equal(cp.asnumpy(execution.scores,stream=producer.stream),reference)
   else:assert np.array_equal(cp.asnumpy(execution.w.winners,stream=producer.stream),reference[expected])
   row=dict(qid=qi,requested_R=requested,k=k,n=len(reference),route_sha256=sha(cells.astype('i8')),plan=plan,is_capacity_default=plan==default,raw_staging_bytes=k*144,all_score_bits_equal=True,all_prefixes_lexsort_equal=True,warm_phasegraph_equal=True,wholequery_graph_final_equal=True,scores_sha256=sha(reference),positions_sha256=sha(expected),phase_graph={key:value for key,value in graph.items() if key not in ('positions','scores')},wholequery_times=times,median_wholequery_cuda_ms=float(np.median([t['cuda_ms'] for t in times])),median_wholequery_wall_ms=float(np.median([t['launch_to_completion_wall_ms'] for t in times])))
   rows.append(row);trials.append(row);print(json.dumps(row),flush=True);release(execution);del execution,warm,graph;gc.collect();cp.get_default_memory_pool().free_all_blocks()
  # Persist actual selected addresses once, independent of equivalent selection implementation.
  j=np.searchsorted(ends,expected,side='right')-1;c=cells[j];addresses=(c%2).astype('i8')*(1<<50)+offsets[c].astype('i8')*4096+(expected-ends[j])*132
  np.savez_compressed(D/f'q{qi}_r{requested}.npz',positions=expected,raw_addresses=addresses,cells=cells,ends=ends,query_id=qi)
# Repeated query sequence through the same persistent corpus/meta/book owners and fresh bounded scratch.
sequence=[]
for qi in qids+list(reversed(qids)):
 cells,q,ends,reference=host_queries[qi];producer.prepare(cells,q)
 for requested in widths:
  plan=best_defaults[(qi,requested)];producer.resize_raw_staging(plan['k']);assert plan['bytes']<=producer.available(None if a.workspace_cap_mib is None else a.workspace_cap_mib*1024**2);execution=producer.allocate(plan);execution.capture();expected=np.sort(np.lexsort((np.arange(len(reference)),reference))[:plan['k']]).astype('i4');times=timed(execution,expected);sequence.append(dict(qid=qi,requested_R=requested,plan=plan,positions_sha256=sha(expected),times=times));release(execution);del execution;gc.collect();cp.get_default_memory_pool().free_all_blocks()
assert input_provenance()==provenance and sourcehash=={name:filehash(ROOT/name) for name in sourcehash},'input/source drift during run'
producer.snap('after_repeated_sequence');obj=dict(config=config,actual_corpus_gpu_bytes=sum(d.nbytes for d in producer.dev),actual_file_sha256=producer.actual_file_sha,max_routed_bound=producer.max_n,rows=rows,sequence=sequence,sequence_hashes_pass=True,sequence_ownership='Persistent corpus/meta/book/input buffers reused across queries; scratch and graphs recreated/released per query, not retained multiquery graphs',ledger=producer.ledger,selection_note='full if memory fits otherwise largest legal tile is capacity default; other legal tiles measured. Per-query fastest observed plan is diagnostic, not an online oracle policy. Wholequery graph includes inputH2D/meta/LUT/ADC/selection. Phasegraph intervals diagnostic and may differ. Warm repeats without uncharged256MiBflush; rawstaging allocated notexecuted.')
(D/'results.json').write_text(json.dumps(obj,indent=2));print('COMPLETE',flush=True)

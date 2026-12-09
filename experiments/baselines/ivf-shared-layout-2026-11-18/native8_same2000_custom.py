"""Existing-validation native producer audit. No fresh confirmation. Build gates first."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import argparse,gc,hashlib,json,socket,time,fcntl
from pathlib import Path
assert socket.gethostname()=='kexin-server'
p=argparse.ArgumentParser();p.add_argument('--bits',type=int,choices=[8],default=8);p.add_argument('--qids',default=','.join(map(str,range(2000))));p.add_argument('--widths',default='20000');p.add_argument('--workspace-cap-mib',type=int);p.add_argument('--repeats',type=int,default=5);p.add_argument('--freeze',required=True);p.add_argument('--tag',required=True);a=p.parse_args();ROOT=Path(__file__).resolve().parent;O=ROOT/'resident6';B=Path('/data/bigann1b-gate');bits=a.bits
freeze=json.loads(Path(a.freeze).read_text())
policy=dict(scope='native8_same2000_custom_v1',bits=8,R=20000,selection='score_then_input_position',raw_ties='integer_distance_then_original_ID',capacity='full_if_fits_else_largest_legal_power_of_two_tile',driver_reserve_bytes=8388608,raw_staging_bytes=2880000)
assert freeze.get('root_approved') is True and freeze.get('policy')==policy,'root-reviewed freeze required'
assert a.qids==','.join(map(str,range(2000))) and a.widths=='20000' and a.workspace_cap_mib is None
for name,h in freeze['source_hashes'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h,'frozen source mismatch'
assert set(freeze['source_hashes'])=={'native8_same2000_custom.py','native_raw_validation.py','adaptive_native_producer.py','bounded_select.py','tiled_select.py','radix_select.py'}
# Keep this descriptor alive for the entire process; all validation versions use
# one stable lock path, so a duplicate output tag cannot bypass exclusivity.
validation_lock=(ROOT/'native_validation.lock').open('a+')
fcntl.flock(validation_lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
# Do not import GPU modules, map/read code outputs, or execute any query before both gates.
index=O if bits==6 else ROOT/'resident8';complete_path=index/f'full_pq8x{bits}_complete.json';audit_path=index/f'full{bits}_complete_audit.json'
assert complete_path.is_file() and audit_path.is_file(),'complete and independent audit gates required'
complete=json.loads(complete_path.read_text());audit=json.loads(audit_path.read_text());assert complete.get('complete') is True and audit.get('exact_parity') is True and audit.get('immutable_sources_pass') is True,'build/audit not qualified';hashes=audit['file_sha256'];paths=[index/f'full_pq8x{bits}_file{d}.bin' for d in (0,1)];assert all(p.name in hashes for p in paths)
assert complete.get('vectors_done')==complete.get('expected_vectors')==1000000000 and audit.get('sampled_cells')==256,'full1B scope/audit mismatch'
import numpy as np,cupy as cp
properties=cp.cuda.runtime.getDeviceProperties(0)
environment=dict(cupy=cp.__version__,cuda_runtime=int(cp.cuda.runtime.runtimeGetVersion()),cuda_driver=int(cp.cuda.runtime.driverGetVersion()),device_name=properties['name'].decode(),device_total_bytes=int(properties['totalGlobalMem']),device_pci_bus=int(properties['pciBusID']),device_pci_device=int(properties['pciDeviceID']))
assert freeze.get('environment')==environment,'frozen GPU/software environment mismatch'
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
D=index/('native_validation_'+a.tag);D.mkdir(exist_ok=True);sourcehash={name:filehash(ROOT/name) for name in ('adaptive_native_producer.py','native_raw_validation.py',Path(__file__).name,'bounded_select.py','tiled_select.py','radix_select.py')};config=dict(bits=bits,qids=qids,widths=widths,budget_cap_mib=a.workspace_cap_mib,source_hashes=sourcehash,complete_sha256=filehash(complete_path),audit_sha256=filehash(audit_path),book_sha256=sha(books),scope='Existingvalidation diagnostic; actualfullcorpusGPU residency. Rawrecord/distance/index staging allocated but rawrefinement/overlap unexecuted. Forced6Bbudget is interface control, notbest6Bpath. No freshconfirmation orE2E.')
config.update(file_provenance=provenance,frozen_routes_sha256=filehash(route_path),layout_sha256=filehash(B/'imi-layout.npz'),centers_sha256=filehash(B/'imi-centers.npz'),scope='Actual full-corpus producer on existing validation queries; forced workspace only when cap supplied. Raw staging allocated, not executed. No fresh confirmation, timing-sample quality qualification or E2E claim.',positions_hash_dtype='little-endian int32 for main and sequence')

assert sourcehash==freeze['source_hashes']
assert not (D/'rows.jsonl').exists() and not (D/'summary.json').exists(),'immutable output destination'
from native_raw_validation import RawValidation2000
helper=RawValidation2000()
config.update(policy=policy,environment=environment,freeze_sha256=filehash(Path(a.freeze)),raw_provenance=helper.provenance,scope='Same2000 validation quality only; stable custom selector, exact CPU raw rerank; no E2E or freshconfirmation')
(D/'config.json').write_text(json.dumps(config,indent=2))
producer=ResidentProducer(bits,paths,books,counts,starts,centers,max_r=20000,reserve_bytes=8388608,expected_file_sha=hashes)
rows=[]
for qi in qids:
 with open(B/'query.bin','rb') as f:f.seek(8+qi*128);q=np.fromfile(f,'u1',128).astype('f4')
 ds=[norm[h]-2*centers[h]@q[h*64:h*64+64] for h in (0,1)];cells=np.argpartition((ds[0][:,None]+ds[1][None,:]).ravel(),316)[:317];ends=np.r_[0,np.cumsum(counts[cells])]
 assert np.array_equal(cells,frozen_routes['probes'][route_index[qi]]) and int(ends[-1])==int(frozen_routes['sizes'][route_index[qi]])
 producer.prepare(cells,q);k=min(20000,producer.n);producer.resize_raw_staging(k);plans=producer.plans(k);assert plans
 plan=next((x for x in plans if x['kind']=='full'),plans[-1]);execution=producer.allocate(plan);output=None
 try:
  execution.capture()
  with producer.stream:execution.query_graph.launch(producer.stream)
  producer.stream.synchronize()
  output=execution.w.out if plan['kind']=='full' else execution.w.ids
  positions=np.sort(cp.asnumpy(output,stream=producer.stream)).astype('i4')
  # A second retained-graph replay checks state reset and ownership per query.
  with producer.stream:execution.query_graph.launch(producer.stream)
  producer.stream.synchronize();again=np.sort(cp.asnumpy(output,stream=producer.stream)).astype('i4')
  assert np.array_equal(positions,again)
  rawrow,addresses=helper.evaluate(qi,positions,cells,ends,requested_width=20000)
  row=dict(rawrow,plan=plan,native_positions_i32_sha256=sha(positions),retained_graph_repeat_equal=True)
  destination=D/f'q{qi:04d}.npz';temporary=D/f'q{qi:04d}.npz.tmp'
  with temporary.open('wb') as f:
   np.savez_compressed(f,positions=positions,raw_addresses=addresses,cells=cells,ends=ends,query_id=qi);f.flush();os.fsync(f.fileno())
  temporary.replace(destination)
  with (D/'rows.jsonl').open('a') as f:f.write(json.dumps(row)+'\n');f.flush();os.fsync(f.fileno())
  rows.append(row);print(json.dumps(dict(qid=qi,strict_recall=row['strict_recall'],distance_recall=row['distance_recall'],plan=plan)),flush=True)
 finally:
  producer.stream.synchronize();execution.graphs.clear();execution.query_graph=None
  del execution,output;gc.collect();cp.get_default_memory_pool().free_all_blocks()
assert len(rows)==2000 and [r['qid'] for r in rows]==list(range(2000))
assert input_provenance()==provenance and sourcehash=={name:filehash(ROOT/name) for name in sourcehash}
helper.verify_sources();producer.snap('terminal')
summary=dict(complete=True,queries=2000,policy=policy,config_sha256=filehash(D/'config.json'),rows_sha256=filehash(D/'rows.jsonl'),actual_corpus_gpu_bytes=sum(x.nbytes for x in producer.dev),actual_file_sha256=producer.actual_file_sha,ledger=producer.ledger)
for field in ('strict_recall','distance_recall'):
 values=np.array([r[field] for r in rows]);summary[field]=dict(mean=float(values.mean()),fraction_at_least_point9=float((values>=.9).mean()),queries_at_least_point9=int((values>=.9).sum()))
temp=D/'summary.json.tmp';temp.write_text(json.dumps(summary,indent=2));temp.replace(D/'summary.json');print('COMPLETE',flush=True)

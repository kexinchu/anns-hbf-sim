"""Two existing validation queries only; GPU descriptor plus functional raw-consumer components, no HBF ingress.
Run only after independent source review. Compilation/numerics restricted to kexin.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import argparse,fcntl,hashlib,json,socket,time,traceback
from pathlib import Path
assert socket.gethostname()=='kexin-server'
ROOT=Path(__file__).resolve().parent;B=Path('/data/bigann1b-gate');O=ROOT/'resident6';I=ROOT/'resident8'
p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--repeats',type=int,default=3);a=p.parse_args()
assert a.repeats==3 and '/' not in a.tag
lock=open(ROOT/'native_validation.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
D=I/('sector_raw_hierarchical_'+a.tag);assert not D.exists(),'fresh immutable output directory required';D.mkdir()
def filehash(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def sha(x):return hashlib.sha256(x.tobytes()).hexdigest()
complete_path=I/'full_pq8x8_complete.json';audit_path=I/'full8_complete_audit.json'
complete=json.loads(complete_path.read_text());audit=json.loads(audit_path.read_text())
assert complete['complete'] and audit['exact_parity'] and audit['immutable_sources_pass']
assert complete['vectors_done']==complete['expected_vectors']==1000000000 and audit['sampled_cells']==256
manifest_path=I/'ordinary_entrypoint_performance_membership.json'
assert filehash(manifest_path)=='3e23745508090c364f3852081120fea51738619e088c5fde8b5425c985bb1020'
membership=json.loads(manifest_path.read_text());route_path=O/'validation2000_routes.npz'
assert filehash(route_path)==membership['bindings']['routes_sha256']
assert filehash(B/'imi-layout.npz')==complete['layout_sha256']
assert filehash(B/'imi-centers.npz')==complete['centers_sha256']
assert filehash(O/'pq8bit/pq8x8.faiss')==complete['codebook_sha256']
import numpy as np
layout=np.load(B/'imi-layout.npz');counts=layout['counts'];offsets=layout['offsets']
assert counts.dtype.kind in 'iu' and offsets.dtype.kind in 'iu' and int(counts.sum())==1000000000
assert np.all(counts>=0) and np.all(offsets>=0) and int(offsets.max())<2**32
# Startup proof required by adjacent dedup: page-aligned, disjoint per-file extents.
for disk in (0,1):
 ids=np.arange(disk,len(counts),2);ids=ids[counts[ids]>0];ids=ids[np.argsort(offsets[ids],kind='stable')]
 begin=offsets[ids].astype('i8');end=begin+(counts[ids].astype('i8')*132+4095)//4096
 assert np.all(begin[1:]>=end[:-1]) and int(end.max())*4096<2**50
 src=complete['sources'][disk];assert int(end.max())*4096<=Path(src['path']).stat().st_size
starts=[np.r_[0,np.cumsum(counts[d::2])] for d in (0,1)]
centers=np.load(B/'imi-centers.npz')['centers'];bookpath=O/'pq8bit/centroids_canonical.npy';books=np.load(bookpath).reshape(8,256,16)
assert sha(books)=='4fc468ad8a25aa7750226be721dce08930a9fb79fcaee5755fb93f29d1db8ef6'
routes=np.load(route_path);route_index={int(q):i for i,q in enumerate(routes['query_ids'])}
paths=[I/f'full_pq8x8_file{d}.bin' for d in (0,1)];hashes=audit['file_sha256'];assert all(x.name in hashes for x in paths)
inputs=[*paths,bookpath,O/'pq8bit/pq8x8.faiss',B/'imi-layout.npz',B/'imi-centers.npz',B/'query.bin',complete_path,audit_path,manifest_path,route_path,*[Path(x['path']) for x in complete['sources']]]
def provenance():return {str(x):dict(bytes=x.stat().st_size,mtime_ns=x.stat().st_mtime_ns) for x in inputs}
before=provenance();host={}
for qi in (1793,111):
 ref=membership['references'][str(qi)];rp=Path(ref['npz_path']);assert filehash(rp)==ref['npz_sha256']
 z=np.load(rp);cells=routes['probes'][route_index[qi]].astype('i8').copy();ends=np.r_[0,np.cumsum(counts[cells])]
 assert len(cells)==317 and len(set(map(int,cells)))==317 and np.array_equal(cells,z['cells']) and np.array_equal(ends,z['ends'])
 expected=np.sort(z['positions']).astype('i4');assert len(expected)==20000 and sha(expected)==ref['positions_i32_sha256']
 with open(B/'query.bin','rb') as f:f.seek(8+qi*128);query=np.fromfile(f,'u1',128).astype('f4')
 slot=np.searchsorted(ends[1:],expected,side='right');c=cells[slot]
 address=((c%2).astype('i8')<<50)+offsets[c].astype('i8')*4096+(expected-ends[slot])*132
 assert np.all(address%4==0)
 if 'raw_addresses' in z:
  assert np.array_equal(np.sort(address),np.sort(z['raw_addresses']))
 # CPU reference uses interval enumeration, independent of GPU two-entry expansion.
 sectors=np.unique(np.concatenate([((address//64)+j)*64 for j in range(3)]));pages=sectors//4096
 page_masks={}
 for page,sector in zip(pages,sectors):page_masks[int(page)]=page_masks.get(int(page),0)|(1<<(int(sector//64)%64))
 host[qi]=(cells,query,ends,expected,address,sectors,page_masks)
raw_reference={}
rawmaps=[np.memmap(src['path'],'u1','r') for src in complete['sources']]
for src,raw in zip(complete['sources'],rawmaps):
 assert Path(src['path']).stat().st_size==src['bytes'] and Path(src['path']).stat().st_mtime_ns==src['mtime_ns']
 assert sha(raw[:1048576])==src['first1MiB_sha256']
for qi,(cells,q,ends,expected,address,sectors,page_masks) in host.items():
 # CPU oracle reads complete132-byte records directly, independent of assembly.
 records=np.empty((len(address),132),'u1');payload=np.empty((len(sectors),64),'u1')
 for disk in (0,1):
  selected=(address>>50)==disk;off=address[selected]&((1<<50)-1)
  records[selected]=rawmaps[disk][off[:,None]+np.arange(132)]
  selected=(sectors>>50)==disk;off=sectors[selected]&((1<<50)-1)
  payload[selected]=rawmaps[disk][off[:,None]+np.arange(64)]
 ids=records[:,:4].copy().view('<u4').reshape(-1);distance=np.square(records[:,4:].astype('i4')-q.astype('i4')).sum(1,dtype='i8')
 assert np.all(ids<1000000000) and len(np.unique(ids))==20000 and np.all(distance<=128*255*255)
 keys=(distance.astype('u8')<<np.uint64(32))|ids.astype('u8');best=np.lexsort((ids,distance))[:10]
 raw_reference[qi]=dict(payload=payload,keys=keys,top10=keys[best],ids=ids,distance=distance)
del rawmaps,records,payload
names=('sector_raw_consumer_hierarchical.py','sector_raw_consumer.py','adaptive_native_producer.py','ordinary_serving.py','bounded_select.py','tiled_select.py','radix_select.py','device_descriptor_frontend.py',Path(__file__).name)
sourcehash={name:filehash(ROOT/name) for name in names}
config=dict(qids=[1793,111],bits=8,R=20000,repeats=3,source_hashes=sourcehash,input_provenance=before,manifest_sha256=filehash(manifest_path),complete_sha256=filehash(complete_path),audit_sha256=filehash(audit_path),driver_reserve_bytes=8*1024**2,scope='Two-query functional raw-consumer component: CPU sector fixture upload outside consumer timer; no physical HBF ingress, issuer or end-to-end measurement.',sector_payload_bytes=192*20000,compact_raw_replacement_additional_bytes=60*20000,top10_alternatives=['single','hierarchical'],payload_lifetime='All192R sector slots remain reserved through all-arrival scoring; no early recycling or compact destination',physical_rx_fifo_bytes_allocated=0)
(D/'startup.json').write_text(json.dumps(config,indent=2))
import cupy as cp
from adaptive_native_producer import ResidentProducer
from ordinary_serving import OrdinaryServing
from device_descriptor_frontend import DescriptorFrontend,precompile_frontend
from sector_raw_consumer_hierarchical import HierarchicalSectorConsumer as SectorRawConsumer,precompile_hierarchical as precompile_consumer
precompile_frontend();precompile_consumer()
def tiny_guards():
 from types import SimpleNamespace
 stream=cp.cuda.Stream(non_blocking=True);meta=np.zeros((317,4),'u4');meta[0,2]=1
 fake=SimpleNamespace(stream=stream,meta=cp.asarray(meta),ends=cp.full(317,80,'i4'),snap=lambda stage:None)
 cp.cuda.Device().synchronize();passed=[]
 for label,values,split,kind in [('empty_less',[0,15,31,62,63],0,'full'),('empty_ties',[0,15,31,62,63],5,'full'),('interleaved',[0,31,63,15,62],3,'full'),('tiled',[0,15,31,62,63],0,'tiled')]:
  k=len(values);state=cp.asarray(np.array([0,0,split,0],'u4'));original=np.array(values,'i4');output=cp.asarray(original)
  serving=SimpleNamespace(method='custom',k=k,last_kind=kind,output=output,w=SimpleNamespace(candidates=cp.empty(1024,'f4'),radix=SimpleNamespace(state=state)))
  front=DescriptorFrontend(fake,k,np.zeros(317,'i8'));front.attach(serving);front.prepare(np.arange(317));cp.cuda.Device().synchronize();front.run();stream.synchronize()
  ordered=np.sort(original);addresses=(1<<50)+ordered.astype('i8')*132
  # Enumerate every requested byte; do not duplicate GPU expansion logic.
  sectors=sorted({(byte//64)*64 for address in addresses for byte in range(int(address),int(address)+132)})
  reference={}
  for sector in sectors:reference[sector//4096]=reference.get(sector//4096,0)|(1<<((sector//64)%64))
  npg,nsec,error=map(int,cp.asnumpy(front.counts));assert error==0 and npg==len(reference) and nsec==len(sectors)
  pages=cp.asnumpy(front.pages[:npg]);masks=cp.asnumpy(front.masks[:npg]);requests=cp.asnumpy(front.sector_addresses[:nsec]);refs=cp.asnumpy(front.record_sector_indices);byteoffset=cp.asnumpy(front.record_byte_offsets)
  assert {int(p):int(m) for p,m in zip(pages,masks)}==reference and sorted(map(int,requests))==sectors
  assert np.array_equal(cp.asnumpy(front.record_positions),ordered) and np.array_equal(cp.asnumpy(output),original)
  for i,address in enumerate(addresses):
   reconstructed=[int(requests[refs[i,j]])+b for j in range(3) for b in range(64)]
   assert reconstructed[int(byteoffset[i]):int(byteoffset[i])+132]==list(range(int(address),int(address)+132))
  passed.append(label)
  del front,serving,state,output
 stream.synchronize();del fake,stream
 return passed
config['tiny_remote_gpu_guards']=tiny_guards()
def tiny_consumer_guards():
 from types import SimpleNamespace
 passed=[]
 for k,mode in [(16,'equal_distance_reverse_ids'),(257,'max_uint8_distance'),(513,'best_last_partial_block'),(769,'spread_blocks'),(521,'best_one_full_block')]:
  stream=cp.cuda.Stream(non_blocking=True)
  fake=SimpleNamespace(stream=stream,max_r=k,raw_records=cp.empty((k,132),'u1'),raw_distances=cp.empty(k,'i8'),raw_indices=cp.empty(k,'i4'),q=cp.zeros(128,'f4'),snap=lambda stage:None)
  consumer=SectorRawConsumer(fake,k);arena=SimpleNamespace(method='custom',k=k,w=SimpleNamespace(candidates=cp.empty(4096,'f4')));consumer.attach(arena)
  records=np.zeros((k,132),'u1');ids=np.arange(k-1,-1,-1,dtype='<i4').astype('<u4');records[:,:4]=ids.view('u1').reshape(k,4)
  if mode=='max_uint8_distance':records[:,4:]=255
  elif mode=='best_last_partial_block':records[:,4:]=100;records[-10:,4:]=0
  elif mode=='spread_blocks':records[:,4:]=100;records[np.arange(0,k,67),4:]=0
  elif mode=='best_one_full_block':records[:,4:]=100;records[256:266,4:]=0
  offsets=((np.arange(k)%16)*4).astype('u1');payload=np.zeros((k,192),'u1')
  for i in range(k):payload[i,int(offsets[i]):int(offsets[i])+132]=records[i]
  refs=cp.asarray(np.arange(3*k,dtype='u4').reshape(k,3));front=SimpleNamespace(k=k,record_sector_indices=refs,record_byte_offsets=cp.asarray(offsets),counts=cp.asarray(np.array([0,3*k,0],'u4')))
  consumer.payload.set(payload.reshape(3*k,64));cp.cuda.Device().synchronize()
  dist=np.square(records[:,4:].astype('i4')).sum(1,dtype='i8');expected=(dist.astype('u8')<<np.uint64(32))|ids.astype('u8')
  for algorithm in ('single','hierarchical'):
   consumer.run(front,algorithm);stream.synchronize()
   assert int(cp.asnumpy(consumer.error)[0])==0 and np.array_equal(cp.asnumpy(consumer.keys),expected)
   assert np.array_equal(cp.asnumpy(consumer.top10),expected[np.lexsort((ids,dist))[:10]])
   if algorithm=='hierarchical':
    union=cp.asnumpy(consumer.local_keys)
    for block in range(consumer.blocks):
     chunk=np.sort(expected[block*256:(block+1)*256]);want=np.full(10,np.iinfo('u8').max,'u8');want[:min(10,len(chunk))]=chunk[:10]
     assert np.array_equal(union[block*10:(block+1)*10],want)
  passed.append(dict(k=k,case=mode,both_algorithms_exact=True))
  del consumer,front,fake,refs,arena;stream.synchronize()
 return passed
config['tiny_consumer_guards']=tiny_consumer_guards()
cp.get_default_memory_pool().free_all_blocks();cp.get_default_pinned_memory_pool().free_all_blocks()
device=cp.cuda.runtime.getDeviceProperties(0)
config['environment']=dict(cupy=cp.__version__,cuda_runtime=int(cp.cuda.runtime.runtimeGetVersion()),cuda_driver=int(cp.cuda.runtime.driverGetVersion()),device_name=device['name'].decode(),device_total_bytes=int(device['totalGlobalMem']))
producer=None;serving=None;frontend=None;consumer=None;rows=[];accounting={}
def serving_memory():
 memory=serving.memory();memory['raw_staging_bytes']=consumer.ledger()['actual_raw_staging_bytes'];memory['raw_staging_format']='192R sector payload +8R compound keys +4R retained indices';return memory
def snapshot(stage):
 if producer is not None:producer.snap(stage);accounting['ledger']=producer.ledger
 if serving is not None:accounting['producer_arena']=serving_memory()
 if frontend is not None and hasattr(frontend,'scratch_bytes'):accounting['frontend']=frontend.ledger()
 if consumer is not None:accounting['consumer']=consumer.ledger()
 (D/'accounting.json').write_text(json.dumps(accounting,indent=2))
def validate(qi,label,pre_frontend=None):
 cells,q,ends,expected,address,sectors,reference=host[qi]
 got=cp.asnumpy(serving.output,stream=producer.stream).astype('i4');assert np.array_equal(np.sort(got),expected)
 if pre_frontend is not None:assert np.array_equal(got,pre_frontend),'frontend changed protected selected output'
 state=cp.asnumpy(frontend.counts);npage,nsector,error=map(int,state)
 assert error==0 and npage==len(reference) and nsector==len(sectors)
 pages=cp.asnumpy(frontend.pages[:npage]);masks=cp.asnumpy(frontend.masks[:npage]);requests=cp.asnumpy(frontend.sector_addresses[:nsector]);csr=cp.asnumpy(frontend.sector_offsets[:npage+1])
 positions=cp.asnumpy(frontend.record_positions);refs=cp.asnumpy(frontend.record_sector_indices);byteoffset=cp.asnumpy(frontend.record_byte_offsets)
 assert len(set(map(int,pages)))==npage and {int(p):int(m) for p,m in zip(pages,masks)}==reference
 assert np.array_equal(np.sort(requests),sectors) and len(np.unique(requests))==nsector
 assert csr[0]==0 and csr[-1]==nsector and np.all(csr[1:]>=csr[:-1])
 for j,(page,mask) in enumerate(zip(pages,masks)):
  expanded=np.array([int(page)*4096+s*64 for s in range(64) if (int(mask)>>s)&1],dtype='u8')
  assert np.array_equal(requests[csr[j]:csr[j+1]],expanded)
 assert np.array_equal(positions,expected) and np.array_equal(byteoffset,address%64) and np.all(refs<nsector)
 assert np.array_equal(requests[refs],np.stack([address//64*64+j*64 for j in range(3)],axis=1))
 # Three sector responses concatenated then [offset:offset+132] exactly recover
 # this record interval; payload bytes are a fixture, not physical responses.
 assert np.all(byteoffset.astype('i4')+132<=192)
 np.savez_compressed(D/f'q{qi}_{label}.npz',positions=got,cells=cells,ends=ends,pages=pages,masks=masks,sector_addresses=requests,sector_offsets=csr,record_positions=positions,record_sector_indices=refs,record_byte_offsets=byteoffset)
 return dict(page_count=npage,sector_count=nsector,sector_payload_bytes=nsector*64,positions_sha256=sha(np.sort(got)),all_descriptor_guards_pass=True)
def load_fixture(qi):
 start=time.perf_counter();requests=cp.asnumpy(frontend.sector_addresses[:int(cp.asnumpy(frontend.counts)[1])])
 sectors=host[qi][5];order=np.searchsorted(sectors,requests);assert np.array_equal(sectors[order],requests)
 payload=np.ascontiguousarray(raw_reference[qi]['payload'][order])
 consumer.payload[:len(payload)].set(payload,stream=producer.stream);producer.stream.synchronize()
 return dict(fixture_seconds_excluded=time.perf_counter()-start,fixture_payload_bytes=payload.nbytes)
def validate_raw(qi,label):
 error=int(cp.asnumpy(consumer.error)[0]);keys=cp.asnumpy(consumer.keys);top=cp.asnumpy(consumer.top10);ref=raw_reference[qi]
 assert error==0 and np.array_equal(keys,ref['keys']) and np.array_equal(top,ref['top10'])
 assert np.array_equal(serving.positions(),host[qi][3]),'consumer altered candidate positions'
 np.savez_compressed(D/f'q{qi}_{label}_raw.npz',keys=keys,top10_keys=top,top10_original_ids=(top&np.uint64(0xffffffff)).astype('u4'),top10_squared_l2=(top>>np.uint64(32)).astype('u4'))
 return dict(exact_all_R_keys_pass=True,exact_top10_originalID_tie_pass=True,top10_sha256=sha(top))
try:
 producer=ResidentProducer(8,paths,books,counts,starts,centers,max_r=20000,reserve_bytes=8*1024**2,expected_file_sha=hashes)
 consumer=SectorRawConsumer(producer,20000)
 frontend=DescriptorFrontend(producer,20000,offsets);producer.stream.synchronize();snapshot('consumer_and_frontend_outputs_before_arena')
 serving=OrdinaryServing(producer,20000,'custom',0);frontend.attach(serving);consumer.attach(serving);snapshot('frontend_attached_after_arena')
 (D/'startup.json').write_text(json.dumps(config,indent=2))
 for qi in (1793,111):
  cells,q,*_=host[qi];frontend.prepare(cells);serving.run(cells,q);producer.stream.synchronize()
  original=cp.asnumpy(serving.output,stream=producer.stream).copy();frontend.run();producer.stream.synchronize()
  validate(qi,'startup',original);load_fixture(qi)
  for algorithm in ('single','hierarchical'):
   consumer.run(frontend,algorithm);producer.stream.synchronize();validate_raw(qi,'startup_'+algorithm)
  snapshot(f'startup_q{qi}_passed')
 begin=cp.cuda.Event();selected=cp.cuda.Event();end=cp.cuda.Event()
 for repeat in range(3):
  for qi in ([1793,111] if repeat%2==0 else [111,1793]):
   cells,q,*_=host[qi];wall=time.perf_counter();begin.record(producer.stream)
   frontend.prepare(cells);serving.run(cells,q);selected.record(producer.stream);frontend.run();end.record(producer.stream);end.synchronize()
   timing=dict(wall_ms=(time.perf_counter()-wall)*1000,producer_interval_ms=float(cp.cuda.get_elapsed_time(begin,selected)),frontend_interval_ms=float(cp.cuda.get_elapsed_time(selected,end)),total_cuda_interval_ms=float(cp.cuda.get_elapsed_time(begin,end)))
   checks=validate(qi,f'pass{repeat}')
   algorithms=('single','hierarchical') if repeat%2==0 else ('hierarchical','single')
   # Reload the identical fixture before EACH algorithm, outside component timers.
   # Do not privilege the second algorithm with an unreported no-upload cache state.
   for algorithm in algorithms:
    fixture=load_fixture(qi)
    raw_wall=time.perf_counter();begin.record(producer.stream);consumer.run(frontend,algorithm);end.record(producer.stream);end.synchronize()
    raw_timing=dict(consumer_wall_ms=(time.perf_counter()-raw_wall)*1000,consumer_cuda_interval_ms=float(cp.cuda.get_elapsed_time(begin,end)))
    raw_checks=validate_raw(qi,f'pass{repeat}_'+algorithm);row=dict(qid=qi,repeat=repeat,algorithm=algorithm,kind=serving.last_kind,n=producer.n,prefix_shared_between_algorithms=True,**timing,**checks,**fixture,**raw_timing,**raw_checks);rows.append(row);print(json.dumps(row),flush=True)
 snapshot('terminal_before_release');memory=serving_memory()
 assert all(sha(np.memmap(src['path'],'u1','r')[:1048576])==src['first1MiB_sha256'] for src in complete['sources'])
 assert provenance()==before and sourcehash=={name:filehash(ROOT/name) for name in sourcehash}
 assert filehash(manifest_path)==config['manifest_sha256']
 for qi in host:
  ref=membership['references'][str(qi)];assert filehash(ref['npz_path'])==ref['npz_sha256']
 result=dict(complete=True,config=config,rows=rows,frontend_memory=frontend.ledger(),consumer_memory=consumer.ledger(),producer_memory=memory,ledger=producer.ledger,actual_file_sha256=producer.actual_file_sha,endpoint='Separate GPU descriptors-ready and preloaded-sector-to-exact-top10 component endpoints; fixture CPU export/read/upload is outside these intervals',timing_scope='Already-routed CPU input includes metadata packing/upload and ordinary producer plus frontend launches. Diagnostic exports, NPZ writes and checks outside timers create between-request gaps; not sustained load. Intervals include host dispatch gaps. Compilation/load/warmup excluded.',receiver_scope='192R sector-payload capacity is allocated and GPU exact scoring/top10 execute; physical HBF receive/AXI issue/credits/asynchronous completion remain unimplemented. CPU/PCIe fixture upload is functional only, not ingress timing.')
 (D/'results.json').write_text(json.dumps(result,indent=2));print('COMPLETE',flush=True)
except Exception as exc:
 accounting['failure']=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
 try:snapshot('failure_before_cleanup')
 except Exception as secondary:accounting['snapshot_error']=repr(secondary)
 raise
finally:
 (D/'accounting.json').write_text(json.dumps(accounting,indent=2))
 if serving is not None:serving.close()

"""SOURCE ONLY combined development qualification phase worker. No timing claim.
--phase routes|extract|quality; --arm six50|seven20|seven30|seven50 for extract.
Separate root freeze: authorized_qualification, source_sha256,input_sha256,
input_stats, environment,limits; orchestrator is the only intended entrypoint.
"""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import argparse,fcntl,hashlib,json,socket,struct,subprocess
from pathlib import Path
import numpy as np
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');B=Path('/data/bigann1b-gate')
G=R/'resident6/geometry_full1b_v1';V=R/'resident7/geometry_codes_v1'
D=R/'resident7/fastmiq_qualification_v1'
ARMS={'six50':(6,50000),'seven20':(7,20000),'seven30':(7,30000),'seven50':(7,50000)}
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def ah(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def stat(p):
 s=Path(p).stat();return dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns,inode=s.st_ino,device=s.st_dev)
def save(p,v):
 t=p.with_suffix('.tmp')
 with t.open('x') as f:json.dump(v,f,indent=2);f.flush();os.fsync(f.fileno())
 t.replace(p)
 fd=os.open(p.parent,os.O_RDONLY)
 try:os.fsync(fd)
 finally:os.close(fd)
def codes(bits):return [(G if bits==6 else V)/f'codes{bits}_file{d}.bin' for d in (0,1)]
def bookpath(bits):return R/('resident6/pq8x6_centroids_canonical.npy' if bits==6 else 'resident7/codec_pilot_v1/centroids_canonical.npy')
def gates(F):
 required_sources={'qualify_fastmiq_geometry.py','run_fastmiq_geometry_qualification.py','frozen_miq_router.py','extract_native7_validation2000_skeleton.py','ordinary_serving.py','adaptive_native_producer.py','adaptive_native_producer_7b.py','bounded_select.py','tiled_select.py','radix_select.py'}
 assert required_sources<=set(F['source_sha256'])
 for n,h in F['source_sha256'].items():assert sha(R/n)==h
 required=[G/'complete.json',G/'independent_audit_v1/summary.json',R/'resident6/geometry_full1b_audit_wrapper_v1/certificate.json',R/'resident6/geometry_full1b_audit_wrapper_v1/terminal.json',R/'resident6/native_geometry6b_parity_v1/complete.json',R/'resident6/native_geometry6b_parity_watchdog_v1/terminal.json',V/'complete.json',V/'contract.json',V/'independent_audit_v1/summary.json',R/'resident7/geometry_codes_watchdog_v1/terminal.json',B/'imi-layout.npz',B/'imi-centers.npz',B/'query.bin',B/'gt.bin',R/'resident6/validation2000_routes.npz',bookpath(6),bookpath(7)]
 assert set(map(str,required))<=set(F['input_sha256'])
 for p,h in F['input_sha256'].items():assert sha(p)==h
 assert F['faiss_version']=='1.15.0' and ah(np.load(B/'imi-centers.npz')['centers'])==F['centers_content_sha256']
 required_stats=[B/'base.bin',*codes(6),*codes(7),G/'raw_file0.bin',G/'raw_file1.bin']
 assert set(map(str,required_stats))<=set(F['input_stats'])
 for p,s in F['input_stats'].items():assert stat(p)==s
 pc=load(G/'complete.json');pa=load(G/'independent_audit_v1/summary.json');cert=load(required[2]);ct=load(required[3])
 assert pc['complete'] and pa['complete'] and pa['rewrite_complete_sha256']==sha(G/'complete.json')
 assert cert['complete'] and cert['returncode']==0 and cert['before_after_equal'] and cert['rewrite_complete_sha256']==sha(G/'complete.json')
 assert cert['audit_summary_sha256']==sha(G/'independent_audit_v1/summary.json') and cert['output_sha256']==pc['output_sha256']
 assert ct['complete'] and ct['returncode']==0 and ct['reason'] is None and sha(required[3])==cert['wrapper_terminal_sha256']
 for p in codes(6)+[G/'raw_file0.bin',G/'raw_file1.bin']:assert stat(p)==cert['output_stats'][str(p)]
 parity=load(required[4]);pt=load(required[5]);assert parity['complete'] and pt['complete'] and pt['returncode']==0 and pt['complete_sha256']==sha(required[4]) and len(parity['rows'])==64
 assert all(all(r[k] for k in ('actual_gpu_candidates_exact','fullscore_permutation_exact','physical_raw_top10_exact')) for r in parity['rows'])
 vc=load(V/'complete.json');va=load(V/'independent_audit_v1/summary.json');vt=load(required[9]);vcontract=load(V/'contract.json')
 assert vc['complete'] and vc['vectors']==1000000000 and vc['output_code_bytes']==7000000000
 assert va['complete'] and va['build_complete_sha256']==sha(V/'complete.json') and all(va[k] for k in ('global_code_hashes_verified','index_and_journal_coverage','exact_parity','immutable_sources_pass'))
 assert vt['complete'] and vt['returncode']==0 and vt['bindings']['complete_sha256']==sha(V/'complete.json')
 assert vcontract['physical_complete_sha256']==sha(G/'complete.json') and vcontract['physical_certificate_sha256']==sha(required[2])
 old=(R/'adaptive_native_producer.py').read_bytes();needle=b'assert bits in (4,6,8);'
 assert old.count(needle)==1 and (R/'adaptive_native_producer_7b.py').read_bytes()==old.replace(needle,b'assert bits in (4,6,7,8);')
 return pc,vc
def query(qid):
 with (B/'query.bin').open('rb') as f:
  assert struct.unpack('<II',f.read(8))==(10000,128);f.seek(8+qid*128);q=np.frombuffer(f.read(128),'u1').copy();assert len(q)==128
 return q
def route_phase(F,fh,counts,centers):
 from frozen_miq_router import FrozenMIQ317
 router=FrozenMIQ317(centers,F['centers_content_sha256'])
 routes=np.empty((2000,317),'u4');labels=np.empty((2000,317),'i8');distances=np.empty((2000,317),'f4');Ns=[];same_set=0;same_order=0
 reference=np.load(R/'resident6/validation2000_routes.npz');assert np.array_equal(reference['query_ids'],np.arange(2000))
 for qi in range(2000):
  router.route(query(qi));observed=router.audit_current();mapped=observed['cells']
  same_set+=int(np.array_equal(np.sort(mapped),np.sort(reference['probes'][qi])));same_order+=int(np.array_equal(mapped,reference['probes'][qi]))
  routes[qi]=mapped;labels[qi]=observed['packed_labels'];distances[qi]=observed['distances'];Ns.append(int(counts[mapped].sum()))
 assert min(Ns)>=50000
 order=sorted(range(2000),key=lambda q:(Ns[q],q));rng=np.random.default_rng(20261130);sample=[]
 for i in range(4):sample.extend(map(int,rng.choice(order[i*500:(i+1)*500],8,replace=False)))
 p=D/'routes.npy';np.save(p,routes);np.save(D/'route_labels.npy',labels);np.save(D/'route_distances.npy',distances)
 save(D/'routes_complete.json',dict(complete=True,freeze_sha256=fh,route_sha256=sha(p),labels_sha256=sha(D/'route_labels.npy'),distances_sha256=sha(D/'route_distances.npy'),counts=Ns,cpu_adc_sample_ids=sample,seed=20261130,faiss_version=F['faiss_version'],legacy_same_set=same_set,legacy_same_order=same_order,scope='Actual single-queryMIQ returned order. Legacy comparisons diagnostic only; no repair/resort. Four extraction processes recompute and match reference; futuretiming must also recompute'))
def cpu_scores(bits,cells,q,counts,starts,centers,books):
 result=np.empty(int(counts[cells].sum()),'f4');offset=0;handles=[p.open('rb') for p in codes(bits)];ks=1<<bits
 try:
  for cell0 in cells:
   cell=int(cell0);n=int(counts[cell]);d=cell%2;handles[d].seek(int(starts[d][cell//2])*bits)
   residual=np.float32(q-np.r_[centers[0,cell//1024],centers[1,cell%1024]])
   table=np.zeros((8,ks),'f4')
   for dim in range(16):
    delta=np.float32(residual.reshape(8,16)[:,dim,None]-books[:,:,dim]);table=np.float32(table+np.float32(delta*delta))
   for lo in range(0,n,65536):
    take=min(65536,n-lo);packed=np.fromfile(handles[d],'u1',take*bits).reshape(take,bits)
    labels=(np.unpackbits(packed,axis=1,bitorder='little').reshape(take,8,bits).astype('u2')*(1<<np.arange(bits))).sum(2)
    score=np.zeros(take,'f4')
    for sub in range(8):score=np.float32(score+table[sub,labels[:,sub]])
    result[offset+lo:offset+lo+take]=score
   offset+=n
 finally:
  for h in handles:h.close()
 return result
def extraction(F,fh,arm,counts,starts,centers,pc,vc):
 bits,k=ARMS[arm];rd=load(D/'routes_complete.json');assert rd['complete'] and rd['freeze_sha256']==fh and sha(D/'routes.npy')==rd['route_sha256']
 routes=np.load(D/'routes.npy');out=D/arm;assert not out.exists();out.mkdir()
 assert sha(D/'route_labels.npy')==rd['labels_sha256'] and sha(D/'route_distances.npy')==rd['distances_sha256']
 labels=np.load(D/'route_labels.npy');distances=np.load(D/'route_distances.npy')
 from frozen_miq_router import FrozenMIQ317
 router=FrozenMIQ317(centers,F['centers_content_sha256'])
 lock=(R/'native_validation.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).decode().strip()
 import cupy as cp
 import ordinary_serving as ordinary
 ordinary.FULL.compile();ordinary.TILE.compile();cp.cuda.Device().synchronize()
 compile_snapshot=dict(free_bytes=int(cp.cuda.runtime.memGetInfo()[0]),pool_bytes=int(cp.get_default_memory_pool().total_bytes()))
 if bits==7:from adaptive_native_producer_7b import ResidentProducer
 else:from adaptive_native_producer import ResidentProducer
 from extract_native7_validation2000_skeleton import diagnostic_extract_one
 props=cp.cuda.runtime.getDeviceProperties(0);env=dict(cupy=cp.__version__,cuda_runtime=int(cp.cuda.runtime.runtimeGetVersion()),cuda_driver=int(cp.cuda.runtime.driverGetVersion()),device_name=props['name'].decode(),device_total_bytes=int(props['totalGlobalMem']));assert env==F['environment']
 books=np.load(bookpath(bits)).reshape(8,1<<bits,16);c=pc if bits==6 else vc
 if bits==7:assert ah(books)==vc['codebook_content_sha256']
 else:assert ah(books)=='bc622d5627ced707de2687966835bc97e8aa85966d5f406ed6bac9793b5aad83'
 p=ResidentProducer(bits,codes(bits),books,counts,starts,centers,max_r=k,reserve_bytes=8388608,expected_file_sha=c['output_sha256'])
 s=ordinary.OrdinaryServing(p,k,'custom',0)
 save(out/'memory.json',dict(environment=env,actual_arena=s.memory(),ledger=p.ledger,ordinary_kernel_precompile=compile_snapshot,scope='Historical144R diagnostic staging, not fullserving descriptor/204R qualification'))
 positions=np.lib.format.open_memmap(out/'positions.npy',mode='w+',dtype='<i4',shape=(2000,k));rows={};sample=rd['cpu_adc_sample_ids'];first=sample+[q for q in range(2000) if q not in set(sample)]
 previous=None
 if bits==7 and arm!='seven20':
  prior=load(D/'seven20/complete.json');assert prior['complete'] and prior['freeze_sha256']==fh and prior['route_sha256']==rd['route_sha256'];previous={r['qid']:r for r in prior['rows']}
 try:
  for qi in first:
   qb=query(qi);router.route(qb);observed=router.audit_current()
   assert np.array_equal(observed['cells'],routes[qi]) and np.array_equal(observed['packed_labels'],labels[qi]) and np.array_equal(observed['distances'].view('u4'),distances[qi].view('u4'))
   result=diagnostic_extract_one(p,s,observed['cells'],qb.astype('f4'));scores=result.pop('scores');got=result.pop('positions');h=ah(scores)
   if previous is not None:assert h==previous[qi]['score_sha256']
   checked=False
   if qi in sample:
    if previous is None:
     ref=cpu_scores(bits,observed['cells'],qb.astype('f4'),counts,starts,centers,books);assert np.array_equal(ref.view('u4'),scores.view('u4'));del ref
    else:assert previous[qi]['independent_cpu_adc_sample_pass']
    checked=True
   positions[qi]=got;rows[qi]=dict(qid=qi,positions_sha256=ah(got),score_sha256=h,independent_cpu_adc_sample_pass=checked,**result)
   del scores,got
   if len(rows)%32==0:positions.flush();save(out/'progress.json',dict(completed_queries=len(rows),all32_cpu_gates_pass=all(q in rows for q in sample)))
  positions.flush();del positions
  with (out/'positions.npy').open('rb') as durable:os.fsync(durable.fileno())
  gates(F)
  assert sha(D/'routes.npy')==rd['route_sha256'] and sha(D/'route_labels.npy')==rd['labels_sha256'] and sha(D/'route_distances.npy')==rd['distances_sha256']
  save(out/'complete.json',dict(complete=True,freeze_sha256=fh,route_sha256=rd['route_sha256'],bits=bits,R=k,positions_file_sha256=sha(out/'positions.npy'),rows=[rows[q] for q in range(2000)],ledger=p.ledger,scope='Actual corpus development candidates +untimed fullscore replay/selection proof. CPU ADC independently checked32; no servingtiming'))
 finally:s.close()
def quality(F,fh,counts,offsets):
 rd=load(D/'routes_complete.json');assert rd['freeze_sha256']==fh and sha(D/'routes.npy')==rd['route_sha256'];routes=np.load(D/'routes.npy')
 matrices={}
 for arm,(_,k) in ARMS.items():
  c=load(D/arm/'complete.json');assert c['complete'] and c['freeze_sha256']==fh and c['route_sha256']==rd['route_sha256'] and sha(D/arm/'positions.npy')==c['positions_file_sha256'];matrices[arm]=np.load(D/arm/'positions.npy',mmap_mode='r');assert matrices[arm].shape==(2000,k)
 pages_total=0;metadata=[]
 for qi in range(2000):
  sets={a:np.asarray(m[qi]) for a,m in matrices.items()};assert np.isin(sets['seven20'],sets['seven30']).all() and np.isin(sets['seven30'],sets['seven50']).all()
  union=np.union1d(sets['six50'],sets['seven50']);cells=routes[qi];ends=np.r_[0,np.cumsum(counts[cells])];j=np.searchsorted(ends,union,side='right')-1
  addr=(cells[j]%2).astype('u8')*(1<<50)+offsets[cells[j]].astype('u8')*4096+(union-ends[j]).astype('u8')*132
  pages=np.unique(np.r_[addr//4096,(addr+131)//4096]);pages_total+=len(pages);metadata.append(dict(qid=qi,union_records=len(union),pages=len(pages)))
 save(D/'union_io_preflight.json',dict(complete=True,rows=metadata,raw_page_bytes=pages_total*4096,limit=F['limits']['quality_raw_page_bytes'],scope='Allarms candidate metadata; noquality outcomes yet'))
 assert pages_total*4096<=F['limits']['quality_raw_page_bytes'],'cap failure: no subset/quality retry'
 dtype=np.dtype([('id','<u4'),('v','u1',128)]);allrows=[];readbytes=0
 raw=[(G/f'raw_file{d}.bin').open('rb') for d in (0,1)]
 try:
  with (B/'gt.bin').open('rb') as gt,(B/'base.bin').open('rb') as base:
   assert struct.unpack('<II',gt.read(8))==(10000,100) and struct.unpack('<II',base.read(8))==(1000000000,128)
   for qi in range(2000):
    union=np.union1d(matrices['six50'][qi],matrices['seven50'][qi]);cells=routes[qi];ends=np.r_[0,np.cumsum(counts[cells])];j=np.searchsorted(ends,union,side='right')-1
    addr=(cells[j]%2).astype('u8')*(1<<50)+offsets[cells[j]].astype('u8')*4096+(union-ends[j]).astype('u8')*132
    pages=np.unique(np.r_[addr//4096,(addr+131)//4096]);cache={}
    for key in map(int,pages):
     d=key>>38;page=key&((1<<38)-1);raw[d].seek(page*4096);payload=raw[d].read(4096);assert len(payload)==4096;cache[key]=payload;readbytes+=4096
    records=np.empty(len(union),dtype=dtype);blob=records.view('u1').reshape(-1,132)
    for i,a in enumerate(map(int,addr)):
     page,off=divmod(a,4096);first=min(132,4096-off);blob[i,:first]=np.frombuffer(cache[page],'u1',count=first,offset=off)
     if first<132:blob[i,first:]=np.frombuffer(cache[page+1],'u1',count=132-first)
    ids=records['id'];assert np.all(ids<1000000000) and len(np.unique(ids))==len(ids)
    q=query(qi).astype('i4');delta=records['v'].astype('i4')-q;dist=(delta*delta).sum(axis=1,dtype='i8')
    gt.seek(8+qi*400);truth=np.fromfile(gt,'<u4',100);assert len(truth)==100
    base.seek(8+int(truth[9])*128);v=np.frombuffer(base.read(128),'u1').astype('i4');assert len(v)==128;tau=int(((v-q)**2).sum(dtype='i8'))
    result=dict(qid=qi,union_pages=len(pages),arms={})
    for arm,m in matrices.items():
     where=np.searchsorted(union,m[qi]);assert np.array_equal(union[where],m[qi]);top=where[np.lexsort((ids[where],dist[where]))[:10]]
     result['arms'][arm]=dict(strict_id_recall=float(np.isin(ids[top],truth[:10]).mean()),distance_threshold_recall=float(np.count_nonzero(dist[top]<=tau)/10),top10_ids=ids[top].tolist(),top10_distances=dist[top].tolist(),top10_ids_sha256=ah(ids[top]),top10_distances_sha256=ah(dist[top]))
    allrows.append(result)
    if len(allrows)%32==0:save(D/'quality_progress.json',dict(completed_queries=len(allrows),raw_page_bytes=readbytes))
 finally:
  for f in raw:f.close()
 assert readbytes==pages_total*4096;summary={}
 for arm in ARMS:
  recalls=np.asarray([r['arms'][arm]['strict_id_recall'] for r in allrows]);mean=float(recalls.mean());fraction=float(np.mean(recalls>=.9))
  summary[arm]=dict(mean_strict_id_recall=mean,fraction_query_strict_recall_ge_09=fraction,joint_point_gate=mean>=.95 and fraction>=.90,mean_distance_threshold_recall=float(np.mean([r['arms'][arm]['distance_threshold_recall'] for r in allrows])))
 assert sha(D/'routes.npy')==rd['route_sha256'] and sha(D/'route_labels.npy')==rd['labels_sha256'] and sha(D/'route_distances.npy')==rd['distances_sha256']
 gates(F);save(D/'quality_complete.json',dict(complete=True,freeze_sha256=fh,route_sha256=rd['route_sha256'],rows=allrows,summary=summary,raw_page_read_bytes=readbytes,scope='Existing2000 development; wholepopulation pointgate mean>=.95 andfractionrecall>=.9 >=.90; no servingtiming/E2E/newheldout'))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--freeze',type=Path,required=True);ap.add_argument('--phase',choices=['routes','extract','quality'],required=True);ap.add_argument('--arm',choices=list(ARMS));a=ap.parse_args()
 assert socket.gethostname()=='kexin-server';F=load(a.freeze);fh=sha(a.freeze);assert F['authorized_qualification'] is True
 pc,vc=gates(F);layout=np.load(B/'imi-layout.npz');counts=layout['counts'];offsets=layout['offsets'];starts=[np.r_[0,np.cumsum(counts[d::2])] for d in (0,1)];centers=np.load(B/'imi-centers.npz')['centers']
 if a.phase=='routes':route_phase(F,fh,counts,centers)
 elif a.phase=='extract':assert a.arm is not None;extraction(F,fh,a.arm,counts,starts,centers,pc,vc)
 else:quality(F,fh,counts,offsets)
 assert sha(a.freeze)==fh;gates(F)
if __name__=='__main__':main()

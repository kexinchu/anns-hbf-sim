"""Actual full6B corpus, forced fixedtile q111 diagnostic. Not best6B or8B timing."""
from pathlib import Path
import socket,json,time,hashlib
import numpy as np,cupy as cp
from tiled_select import TiledWorkspace
assert socket.gethostname()=='kexin-server'
O=Path(__file__).parent/'resident6';B=Path('/data/bigann1b-gate');D=O/'tiled_native6_q111';D.mkdir(exist_ok=True);setup_start=time.perf_counter()
qi=111;bits=6;R=60000;T=1048576;layout=np.load(B/'imi-layout.npz');counts=layout['counts'];pageoffsets=layout['offsets'];starts=[np.r_[0,np.cumsum(counts[d::2])] for d in (0,1)];centers=np.load(B/'imi-centers.npz')['centers'];norm=(centers**2).sum(2);books=np.load(O/'pq8x6_centroids_canonical.npy').reshape(8,64,16)
def sha(a):return hashlib.sha256(a.tobytes()).hexdigest()
assert sha(books)==json.loads((O/'pq_lifetime_audit.json').read_text())['reference_sha256'];queries=np.memmap(B/'query.bin','u1','r',offset=8,shape=(10000,128));q=queries[qi].astype('f4');ds=[norm[h]-2*centers[h]@q[h*64:h*64+64] for h in (0,1)];cells=np.argpartition((ds[0][:,None]+ds[1][None,:]).ravel(),316)[:317];ends=np.r_[0,np.cumsum(counts[cells])];n=int(ends[-1]);meta=np.empty((317,3),'i8');tables=[]
lut_start=time.perf_counter()
for j,c in enumerate(cells):
 meta[j]=[starts[c%2][c//2],c%2,ends[j]];coarse=np.r_[centers[0,c//1024],centers[1,c%1024]];qr=(q-coarse).reshape(8,16);tables.append(((books-qr[:,None,:])**2).sum(2))
tables=np.asarray(tables,'f4');lut_cpu_ms=(time.perf_counter()-lut_start)*1000;cpu_setup_ms=(time.perf_counter()-setup_start)*1000;upload_start=time.perf_counter();gm=cp.asarray(meta);ge=cp.asarray(ends[1:].astype('i4'));gt=cp.asarray(tables);cp.cuda.Device().synchronize();metadata_lut_upload_wall_ms=(time.perf_counter()-upload_start)*1000;files=[O/f'full_pq8x6_file{d}.bin' for d in (0,1)];dev=[];load=[];ledger=[]
def snap(label):
 free,total=cp.cuda.runtime.memGetInfo();ledger.append(dict(label=label,free_bytes=free,total_bytes=total,pool_used=cp.get_default_memory_pool().used_bytes(),pool_reserved=cp.get_default_memory_pool().total_bytes()))
snap('before_corpus')
for d,p in enumerate(files):
 assert p.stat().st_size==int(starts[d][-1])*bits;mm=np.memmap(p,'u1','r');t=time.perf_counter();dev.append(cp.asarray(mm));cp.cuda.Device().synchronize();load.append(time.perf_counter()-t)
snap('actual_full6B_loaded')
adc=cp.RawKernel(r'''
extern "C" __global__ void adc(const unsigned char*f0,const unsigned char*f1,const long long*meta,const int*ends,const float*table,float*out,const int*offset,int n,int tile,int bits,int ks){
 int j=blockIdx.x*256+threadIdx.x;if(j>=tile)return;int i=offset[0]+j;if(i>=n){out[j]=__int_as_float(0x7f800000);return;}
 int lo=0,hi=317;while(lo<hi){int m=(lo+hi)/2;if(ends[m]<=i)lo=m+1;else hi=m;}int r=lo;long long local=i-meta[r*3+2],pos=meta[r*3]+local;const unsigned char*p=(meta[r*3+1]?f1:f0)+pos*bits;float s=0;
 for(int m=0;m<8;m++){int bit=m*bits,byte=bit/8,shift=bit%8;int v=p[byte]>>shift;if(shift+bits>8)v|=p[byte+1]<<(8-shift);v&=(1<<bits)-1;s+=table[(r*8+m)*ks+v];}out[j]=s;}
''','adc',options=('--fmad=false',))
w=TiledWorkspace(T,R);stream=cp.cuda.Stream(non_blocking=True)
def run_adc():adc(((T+255)//256,),(256,),(dev[0],dev[1],gm,ge,gt,w.candidates[R:],w.offset,np.int32(n),np.int32(T),np.int32(bits),np.int32(1<<bits)))
w.offset.fill(0);run_adc();w.run_step();cp.cuda.Device().synchronize()
with stream:
 stream.begin_capture();run_adc();adcgraph=stream.end_capture()
 stream.begin_capture();w.run_step();mergegraph=stream.end_capture()
snap('graphs_captured');cpu_scores=np.load(O/'tiled_actual6_scores_q111.npy',mmap_mode='r');assert len(cpu_scores)==n;expected=np.sort(np.lexsort((np.arange(n),cpu_scores))[:R]);rows=[];allhashes=[]
# First ordinary warm pass; then three repeated captured query passes, same owners.
for repeat in range(4):
 w.reset();cp.cuda.Stream.null.synchronize();passhash=[];gpuhost=np.empty(n,'f4') if repeat==0 else None
 for tileid,offset in enumerate(range(0,n,T)):
  size=min(T,n-offset)
  with stream:
   w.offset.fill(offset);begin=cp.cuda.Event();middle=cp.cuda.Event();end=cp.cuda.Event();begin.record()
   if repeat==0:run_adc()
   else:adcgraph.launch(stream)
   middle.record()
   if repeat==0:w.run_step()
   else:mergegraph.launch(stream)
   end.record()
  end.synchronize();export_start=time.perf_counter();ids=cp.asnumpy(w.ids,stream=stream);assert (ids>=0).all() and np.all(ids[:-1]<ids[1:]);scores=cp.asnumpy(w.winners,stream=stream);rawscores=cp.asnumpy(w.candidates[R:R+size],stream=stream);assert np.array_equal(rawscores,cpu_scores[offset:offset+size]);passhash.append((sha(ids),sha(scores),sha(rawscores)));j=np.searchsorted(ends,ids,side='right')-1;selectedcells=cells[j];fileids=(selectedcells%2).astype('i4');byteoffsets=pageoffsets[selectedcells].astype('i8')*4096+(ids-ends[j])*132;addresses=fileids.astype('i8')*(1<<50)+byteoffsets
  if repeat==0:
   gpuhost[offset:offset+size]=rawscores;reference=np.sort(np.lexsort((np.arange(offset+size),cpu_scores[:offset+size]))[:R]);assert np.array_equal(ids,reference)
   np.savez_compressed(D/f'tile{tileid:03d}.npz',global_positions=ids,scores=scores,raw_addresses=addresses,raw_file_ids=fileids,raw_byte_offsets=byteoffsets,record_bytes=132,page_first=byteoffsets//4096,page_last=(byteoffsets+131)//4096,score_offset=offset,score_count=size,cells=cells,ends=ends)
  rows.append(dict(repeat=repeat,captured=repeat>0,tile=tileid,offset=offset,count=size,adc_cuda_ms=float(cp.cuda.get_elapsed_time(begin,middle)),merge_cuda_ms=float(cp.cuda.get_elapsed_time(middle,end)),combined_cuda_ms=float(cp.cuda.get_elapsed_time(begin,end)),diagnostic_export_validation_ms=(time.perf_counter()-export_start)*1000,selected_sha256=sha(ids),winner_scores_sha256=sha(scores),tile_scores_sha256=sha(rawscores),raw_addresses_sha256=sha(addresses)))
 assert np.array_equal(ids,expected)
 if repeat==0:assert np.array_equal(gpuhost,cpu_scores);np.save(D/'full_gpu_scores.npy',gpuhost)
 allhashes.append(passhash);assert passhash==allhashes[0]
snap('after_repeated_queries')
# Aggregate provisional membership against final set; this is hindsight, not a policy.
provisional=[]
for tileid in range((n+T-1)//T):
 z=np.load(D/f'tile{tileid:03d}.npz');ids=z['global_positions'];namespace=z['raw_file_ids'].astype('i8')*(1<<38);pages=np.r_[namespace+z['page_first'],namespace+z['page_last']];provisional.append(dict(tile=tileid,final_member_count=int(np.isin(ids,expected).sum()),provisional_count=len(ids),unique_raw_pages_including_crossings=int(len(np.unique(pages))),crossing_records=int(np.count_nonzero(z['page_first']!=z['page_last']))))
obj=dict(qid=qi,bits=bits,n=n,k=R,tile=T,actual_corpus_gpu_bytes=sum(x.nbytes for x in dev),load_seconds=load,canonical_book_sha256=sha(books),cpu_gpu_full_scores_bit_equal=True,all_prefix_topR_lexsort_equal=True,final_topR_lexsort_equal=True,warm_graph_all_tile_id_hashes_equal=True,repeated_captured_query_passes=3,workspace_bytes=w.bytes,rows=rows,provisional_membership=provisional,ledger=ledger,scope='Actualfull1B6Bcorpus forcedtileq111 diagnostic, notbest6Bpathor8Btiming. CPUroute and CPU LUT construction/upload excluded. CUDA events cover actualglobalADC and exactmerge in separate capturedgraphs; noHBF/rawrefinement/overlap. Instrumented per-tile D2H/hash/log work occurs outside events and perturbs cache/walltimelines: do not treat cumulativeCUDA as unperturbed releasewallclock. GenericbitsADC hook only;8Bunexecuted.')
obj.update(cpu_setup_wall_ms=cpu_setup_ms,lut_cpu_ms=lut_cpu_ms,metadata_lut_upload_wall_ms=metadata_lut_upload_wall_ms,raw_gather_executed=False,raw_scoring_executed=False,address_namespace='file_id and byte_offset in existing cells.bin files; bank/physical placement is a separate model',every_tile_score_hash_warm_graph_exact=True)
(O/'fullresident_tiled6_q111.json').write_text(json.dumps(obj,indent=2));print(json.dumps({k:v for k,v in obj.items() if k not in ('rows','provisional_membership')}),flush=True)

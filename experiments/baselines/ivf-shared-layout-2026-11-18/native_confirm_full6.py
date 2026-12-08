"""GPU-selected candidate quality confirmation; CPU integer raw rerank. No E2E timing.
Confirmation requires an explicit source/membership/representation freeze before query I/O.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,ast,gc,hashlib,json,socket,time
from pathlib import Path

def digest(b):return hashlib.sha256(b).hexdigest()
def require(condition,message):
 if not condition:raise RuntimeError(message)

def source_contract(root):
 return {key:digest((root/name).read_bytes()) for key,name in [('source_sha256','native_confirm_full6.py'),('v6_source_sha256','gpu_full_resident_v6.py'),('bounded_selector_sha256','bounded_select.py'),('radix_source_sha256','radix_select.py')]}

def file_provenance(root):
 base=Path('/data/bigann1b-gate');other=Path('/home/kexin/bigann1b-imi-runs');out=root/'resident6'
 paths={'code4_file0':base/'imi-runs/residual-filter.bin','code4_file1':other/'residual-filter.bin','code6_file0':out/'full_pq8x6_file0.bin','code6_file1':out/'full_pq8x6_file1.bin','raw_file0':base/'imi-runs/cells.bin','raw_file1':other/'cells.bin','queries':base/'query.bin','ground_truth':base/'gt.bin','base_vectors':base/'base.bin','coarse_centers':base/'imi-centers.npz'}
 return {key:dict(path=str(path),bytes=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns) for key,path in paths.items()}

def check_file_provenance(frozen,current):
 require(frozen==current,'frozen file_provenance mismatch (path,size ormtime_ns)')

def authorize(mode,manifest_path,root,validation_ids):
 # No query/GT file opens, CuPy imports, GPU allocation or confirmation membership generation above this gate.
 hashes=source_contract(root)
 if mode=='validate':
  ids=[int(x) for x in validation_ids.split(',')];require(ids and len(ids)==len(set(ids)) and all(0<=x<2000 for x in ids),'validation only permits unique IDs0..1999')
  return dict(widths={'pq8x4':[200000],'pq8x6':[50000]}),ids,hashes,None
 require(manifest_path.is_file(),'confirmation requires existing explicit root freeze manifest')
 frozen=json.loads(manifest_path.read_text());gate=frozen.get('native_confirmation',{})
 require(gate.get('authorized') is True,'native_confirmation.authorized must be true')
 for key,value in hashes.items():require(gate.get(key)==value,'frozen '+key+' mismatch')
 ids=gate.get('query_ids');require(isinstance(ids,list) and len(ids)==1024 and all(type(x) is int for x in ids),'freeze must contain exactly1024 integer query IDs')
 require(len(set(ids))==1024 and all(2000<=x<10000 for x in ids),'confirmation IDs must be unique and outside0..1999')
 rawids=b''.join(x.to_bytes(8,'little',signed=True) for x in ids);require(gate.get('query_ids_sha256')==digest(rawids),'frozen membership hash mismatch')
 require(gate.get('route_order')=='numpy_argpartition_original_317','frozen route order missing/mismatch')
 require(gate.get('candidate_tie_rule')=='gpu_float32_score_then_global_input_position','candidate tie contract mismatch')
 require(gate.get('raw_tie_rule')=='integer_squared_L2_then_original_ID','raw tie contract mismatch')
 require(frozen.get('cascade',[])==[],'this native runner does not authorize cascade evaluation')
 return frozen,ids,hashes,digest(manifest_path.read_bytes())

def raw_kernel_from_v6(cp,path,name):
 tree=ast.parse(path.read_text())
 node=next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets))
 require(isinstance(node,ast.Call),'unexpected V6 kernel definition')
 return cp.RawKernel(*(ast.literal_eval(a) for a in node.args),**{k.arg:ast.literal_eval(k.value) for k in node.keywords})

def main():
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=['validate','confirmation'],required=True);p.add_argument('--manifest',type=Path);p.add_argument('--validation-ids',default='111,354');p.add_argument('--check-gate-only',action='store_true');a=p.parse_args()
 require(socket.gethostname()=='kexin-server','remote execution only')
 root=Path(__file__).resolve().parent;O=root/'resident6';B=Path('/data/bigann1b-gate');manifest=a.manifest or O/'full6_quality_cost_frozen.json'
 selection,ids,hashes,freeze_sha=authorize(a.mode,manifest,root,a.validation_ids)
 provenance=file_provenance(root)
 if a.mode=='confirmation':check_file_provenance(selection['native_confirmation'].get('file_provenance'),provenance)
 if a.check_gate_only:print(json.dumps(dict(gate_passed=True,mode=a.mode,query_count=len(ids),source_hashes=hashes)));return
 import numpy as np
 import cupy as cp
 from bounded_select import BoundedWorkspace
 widths=selection.get('widths',{});require(set(widths)=={'pq8x4','pq8x6'},'exactly the frozen4B and6B models are required')
 for values in widths.values():require(isinstance(values,list) and values and all(type(k) is int and 10<=k<2**31 for k in values) and len(values)==len(set(values)),'invalid frozen widths')
 if a.mode=='confirmation':
  excluded=np.random.default_rng(20261118).permutation(np.arange(2000,10000))[:128]
  require(not np.isin(ids,excluded).any(),'confirmation overlaps previously inspected128 IDs')
 layout_path=B/'imi-layout.npz';layout_hash=digest(layout_path.read_bytes());layout=np.load(layout_path);counts,offsets=layout['counts'],layout['offsets'];centers=np.load(B/'imi-centers.npz')['centers'];norm=(centers**2).sum(2);starts=[np.r_[0,np.cumsum(counts[d::2])] for d in (0,1)]
 require(len(counts)==1048576 and int(counts.sum())==1000000000,'unexpected corpus/layout')
 maxn=int(np.sort(counts)[-317:].sum());require(maxn<2**31,'selector int32 universe overflow')
 folders=[B/'imi-runs',Path('/home/kexin/bigann1b-imi-runs')]
 complete=json.loads((O/'full_pq8x6_complete.json').read_text());require(complete['complete'] is True,'6B corpus incomplete')
 books={'pq8x4':np.load(B/'residual-filter-subcenters.npy').reshape(8,16,16).copy(),'pq8x6':np.load(O/'pq8x6_centroids_canonical.npy').reshape(8,64,16).copy()}
 bookhash={key:digest(book.tobytes()) for key,book in books.items()};require(bookhash['pq8x6']==json.loads((O/'pq_lifetime_audit.json').read_text())['reference_sha256'],'canonical6B book mismatch')
 if a.mode=='confirmation':
  gate=selection['native_confirmation'];require(gate.get('layout_sha256')==layout_hash,'frozen layout mismatch');require(gate.get('book_content_sha256')==bookhash,'frozen codebook mismatch')
 for book in books.values():require(np.isfinite(book).all(),'nonfinite book')
 # All authorization and representation checks precede the first query/GT file open.
 def readrow(path,qi,dtype,width):
  with open(path,'rb') as f:f.seek(8+qi*np.dtype(dtype).itemsize*width);row=np.fromfile(f,dtype=dtype,count=width)
  require(len(row)==width,'short row read');return row
 raw=[np.memmap(f/'cells.bin','u1','r') for f in folders];dt=np.dtype([('id','<u4'),('v','u1',128)])
 output=O/('native_confirmation' if a.mode=='confirmation' else 'native_confirmation_validation_'+hashes['source_sha256'][:12]);output.mkdir(exist_ok=True);result_path=output/'results.json'
 config=dict(source_hashes=hashes,freeze_sha256=freeze_sha,mode=a.mode,query_ids=ids,query_ids_sha256=digest(np.asarray(ids,dtype='<i8').tobytes()),widths=widths,layout_sha256=layout_hash,book_content_sha256=bookhash,max_routed_bound=maxn,candidate_tie_rule='gpu_float32_score_then_global_input_position',raw_tie_rule='integer_squared_L2_then_original_ID',scope='NativeGPUcandidate quality only; CPUinteger rawrerank. Boundedselector differs from V6timingimplementation; noGPUrawruntime orE2E claim.')
 config['file_provenance']=provenance
 result=json.loads(result_path.read_text()) if result_path.exists() else dict(config=config,rows=[],ledger=[])
 require(result['config']==config,'resume provenance changed; preserve prior run under a different output directory')
 done={(r['model'],r['qid']) for r in result['rows']}
 def save():
  tmp=result_path.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2));tmp.replace(result_path)
 def snap(label):
  free,total=cp.cuda.runtime.memGetInfo();result['ledger'].append(dict(label=label,free_bytes=free,total_bytes=total,pool_used=cp.get_default_memory_pool().used_bytes(),pool_reserved=cp.get_default_memory_pool().total_bytes()))
 hmeta=np.empty((len(counts),3),'i8');hmeta[:,0]=counts
 for d in (0,1):hmeta[d::2,1]=starts[d][:-1];hmeta[d::2,2]=d
 adc=raw_kernel_from_v6(cp,root/'gpu_full_resident_v6.py','kernel');build=raw_kernel_from_v6(cp,root/'gpu_full_resident_v6.py','build_meta');lut=raw_kernel_from_v6(cp,root/'gpu_full_resident_v6.py','lut_kernel')
 def run_model(model):
  bits=4 if model=='pq8x4' else 6;paths=[f/'residual-filter.bin' for f in folders] if bits==4 else [O/f'full_pq8x6_file{d}.bin' for d in (0,1)]
  require(all(p.stat().st_size==int(starts[d][-1])*bits for d,p in enumerate(paths)),'codefile size mismatch')
  dev=[cp.asarray(np.memmap(path,'u1','r')) for path in paths];globalmeta=cp.asarray(hmeta);coarse=cp.asarray(centers);book=cp.asarray(books[model]);cells_gpu=cp.empty(317,'i8');qgpu=cp.empty(128,'f4');meta=cp.empty((317,4),'i8');prefix=cp.empty(317,'i4');table=cp.empty((317,8,1<<bits),'f4');scores=cp.empty(maxn,'f4');workspace=BoundedWorkspace(maxn,min(max(widths[model]),maxn));out_storage=workspace.out
  stream=cp.cuda.Stream(non_blocking=True);snap(model+'_reusable_allocation');trace_dir=output/model;trace_dir.mkdir(exist_ok=True)
  for qi in ids:
   if (model,qi) in done:continue
   check_file_provenance(provenance,file_provenance(root))
   started=time.monotonic();qbytes=readrow(B/'query.bin',qi,'u1',128);q=qbytes.astype('f4');truth=readrow(B/'gt.bin',qi,'<u4',100);gtvector=readrow(B/'base.bin',int(truth[9]),'u1',128);tau=int(((gtvector.astype('i4')-qbytes.astype('i4'))**2).sum(dtype='i8'))
   ds=[norm[h]-2*centers[h]@q[h*64:h*64+64] for h in (0,1)];cells=np.argpartition((ds[0][:,None]+ds[1][None,:]).ravel(),316)[:317];sizes=counts[cells];ends=np.r_[0,np.cumsum(sizes)];n=int(ends[-1]);require(0<n<=maxn,'invalid routed universe');blocks=int(((sizes+255)//256).sum())
   cells_gpu.set(cells.astype('i8'));qgpu.set(q);cp.cuda.Stream.null.synchronize();workspace.n=n;workspace.nb=(n+255)//256;scoreview=scores[:n]
   def produce():
    build((1,),(512,),(cells_gpu,globalmeta,meta,prefix));lut(((317*8*(1<<bits)+255)//256,),(256,),(cells_gpu,qgpu,coarse,book,table,np.int32(1<<bits)));adc((blocks,),(256,),(dev[0],dev[1],meta,prefix,table,scores,np.int32(bits),np.int32(bits),np.int32(1<<bits)))
   with stream:produce()
   stream.synchronize();warm_scores=cp.asnumpy(scoreview,stream=stream);require(np.isfinite(warm_scores).all() and (warm_scores>=0).all(),'invalid GPU scores');warm_hash=digest(warm_scores.tobytes())
   trace=dict(route_cells=cells,ends=ends,query_id=np.array(qi));rows={}
   for requested in widths[model]:
    k=min(requested,n);workspace.k=k;workspace.out=out_storage[:k]
    with stream:workspace(scoreview)
    stream.synchronize();warm_ids=cp.asnumpy(workspace.out,stream=stream)
    with stream:stream.begin_capture();produce();workspace(scoreview);graph=stream.end_capture()
    for replay in range(2):
     graph.launch(stream);stream.synchronize();got=cp.asnumpy(workspace.out,stream=stream);check_scores=cp.asnumpy(scoreview,stream=stream);require(np.array_equal(got,warm_ids),'warm/graph ID mismatch');require(digest(check_scores.tobytes())==warm_hash,'warm/graph score mismatch')
    # Graph destroyed before its reusable score/output views change on the next query/width.
    del graph,check_scores;gc.collect()
    if a.mode=='validate':reference=np.lexsort((np.arange(n),warm_scores))[:k];require(np.array_equal(np.sort(got),np.sort(reference)),'GPUscore lexsort mismatch')
    chosen=np.sort(got);j=np.searchsorted(ends,chosen,side='right')-1;local=chosen-ends[j];rid=np.empty(k,'u4');exact=np.empty(k,'i8');addresses=np.empty(k,'i8')
    for jj in np.unique(j):
     mask=j==jj;c=int(cells[jj]);off=int(offsets[c])*4096;records=raw[c%2][off:off+int(counts[c])*132].view(dt)[local[mask]];rid[mask]=records['id'];delta=records['v'].astype('i4')-qbytes.astype('i4');exact[mask]=(delta*delta).sum(axis=1,dtype='i8');addresses[mask]=int(c%2)*(1<<50)+off+local[mask]*132
    require((rid<1000000000).all(),'invalid original ID');top=np.lexsort((rid,exact))[:10];require(len(top)==10,'fewer than10 selected records');pages=addresses//4096;cross=addresses%4096+132>4096
    rows[str(requested)]=dict(requested_R=requested,actual_R=k,strict_id_recall=float(np.isin(rid[top],truth[:10]).mean()),distance_threshold_recall=float(np.count_nonzero(exact[top]<=tau)/10),raw_pages=int(len(np.unique(np.r_[pages,pages[cross]+1]))),selected_positions_sha256=digest(chosen.tobytes()),raw_addresses_sha256=digest(addresses.tobytes()),exact_top10_ids=rid[top].tolist(),exact_top10_distances=exact[top].tolist(),warm_graph_scores_and_positions_equal=True)
    trace[f'r{requested}_positions']=chosen;trace[f'r{requested}_raw_addresses']=addresses;trace[f'r{requested}_original_ids']=rid;trace[f'r{requested}_top10_ids']=rid[top]
   np.savez_compressed(trace_dir/f'q{qi}.npz',**trace)
   result['rows'].append(dict(model=model,qid=qi,routed_vectors=n,route_cells_sha256=digest(cells.tobytes()),gpu_scores_sha256=warm_hash,gt_distance_threshold=tau,widths=rows,quality_evaluation_wall_seconds=time.monotonic()-started));save();print(json.dumps(dict(model=model,qid=qi,n=n,widths=rows)),flush=True)
   del warm_scores,scoreview,trace
  cp.cuda.Device().synchronize()
 for model in ('pq8x4','pq8x6'):
  run_model(model);gc.collect();cp.get_default_memory_pool().free_all_blocks();snap(model+'_released');save()
 check_file_provenance(provenance,file_provenance(root));result['complete']=len(done|{(r['model'],r['qid']) for r in result['rows']})==2*len(ids);save();print('COMPLETE',flush=True)
if __name__=='__main__':main()

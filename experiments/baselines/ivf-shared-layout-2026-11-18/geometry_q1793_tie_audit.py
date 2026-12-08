"""CPU-only virtual code-order tie audit, gated by entire original native score SHA.
Only existing validation q1793. No approximate-score substitution, GPU or corpus rewrite.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import ast,json,hashlib,socket,time,resource
import numpy as np
from legacy_simulate import simulate
assert socket.gethostname()=='kexin-server'
ROOT=Path(__file__).resolve().parent;O=ROOT/'resident6';B=Path('/data/bigann1b-gate');D=O/'geometry_q1793';qid=1793

def sha(a):return hashlib.sha256(a.tobytes()).hexdigest()
def row(path,i,dtype,width):
 with open(path,'rb') as f:f.seek(8+i*np.dtype(dtype).itemsize*width);return np.fromfile(f,dtype=dtype,count=width)
# Reuse only the audited pure page-count/model function, never execute geometry main.
tree=ast.parse((ROOT/'geometry_1b_q1793.py').read_text());node=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='page_stats');ns=dict(np=np,simulate=simulate);exec(compile(ast.Module(body=[node],type_ignores=[]),'geometry_page_stats','exec'),ns);page_stats=ns['page_stats']
g=json.loads((O/'geometry_q1793_summary.json').read_text());assert g['qid']==qid;expected_perms={r['cell']:r['permutation_sha256'] for r in g['cell_rows']};layout=np.load(B/'imi-layout.npz');counts,offsets=layout['counts'],layout['offsets'];centers=np.load(B/'imi-centers.npz')['centers'];starts=[np.r_[0,np.cumsum(counts[d::2])] for d in (0,1)];rawpaths=[B/'imi-runs/cells.bin',Path('/home/kexin/bigann1b-imi-runs/cells.bin')];dt=np.dtype([('id','<u4'),('v','u1',128)]);qbytes=row(B/'query.bin',qid,'u1',128);q=qbytes.astype('f4');truth=row(B/'gt.bin',qid,'<u4',100);v=row(B/'base.bin',int(truth[9]),'u1',128);tau=int(((v.astype('i4')-qbytes.astype('i4'))**2).sum(dtype='i8'));results={};started=time.perf_counter()
for bits,R in ((4,200000),(6,50000)):
 tracepath=O/f'full_native_qualified16_{bits}b_r{R}_q{qid}.npz';z=np.load(tracepath);cells=z['cells'];ends=z['ends'];n=int(ends[-1]);assert n==g['materialized_vectors'];native_path=O/f'gpu_full_resident_qualified16_{bits}b_r{R}.json';native=json.loads(native_path.read_text());reference=next(r for r in native['rows'] if r['qid']==qid)
 books=np.load(B/'residual-filter-subcenters.npy').reshape(8,16,16) if bits==4 else np.load(O/'pq8x6_centroids_canonical.npy').reshape(8,64,16);assert sha(books)==native['codebook_sha256'];codepaths=[B/'imi-runs/residual-filter.bin',Path('/home/kexin/bigann1b-imi-runs/residual-filter.bin')] if bits==4 else [O/f'full_pq8x6_file{d}.bin' for d in (0,1)];codes=[np.memmap(p,'u1','r').reshape(-1,bits) for p in codepaths];scores=np.empty(n,'f4');newrank=np.empty(n,'i4')
 for j,c0 in enumerate(cells):
  c=int(c0);size=int(counts[c]);code=codes[c%2][starts[c%2][c//2]:starts[c%2][c//2]+size];coarse=np.r_[centers[0,c//1024],centers[1,c%1024]];residual=(q-coarse).reshape(8,16);table=np.zeros((8,1<<bits),'f4')
  # V6 LUT --fmad=false: float32 subtract, separate square, 16 sequential float32 additions.
  for dim in range(16):d=books[:,:,dim]-residual[:,dim,None];table+=d*d
  score=np.zeros(size,'f4')
  # V6 ADC: eight sequential float32 additions; no cross-record reduction.
  for sub in range(8):
   bit=sub*bits;byte=bit//8;shift=bit%8;label=code[:,byte].astype('u2')>>shift
   if shift+bits>8:label|=code[:,byte+1].astype('u2')<<(8-shift)
   score+=table[sub,label&((1<<bits)-1)]
  scores[ends[j]:ends[j+1]]=score;perm=np.load(D/f'cell{c}_new_to_old.npy');assert sha(perm)==expected_perms[c];inverse=np.empty(size,'i4');inverse[perm]=np.arange(size,dtype='i4');newrank[ends[j]:ends[j+1]]=ends[j]+inverse
 digest=sha(scores);refhash=reference['scores_sha256'];entry=dict(bits=bits,R=R,score_sha256=digest,reference_native_score_sha256=refhash,entire_native_scores_exact=digest==refhash,native_source_json_sha256=hashlib.sha256(native_path.read_bytes()).hexdigest(),geometry_summary_sha256=hashlib.sha256((O/'geometry_q1793_summary.json').read_bytes()).hexdigest())
 if digest!=refhash:
  entry.update(reselection_executed=False,reason='Full score SHA mismatch: fail closed, no quality or permutation-score equivalence claim');results[str(bits)]=entry;continue
 k=min(R,n);original=np.lexsort((np.arange(n,dtype='i4'),scores))[:k];assert np.array_equal(np.sort(original),np.sort(z['positions']));changed=np.lexsort((newrank,scores))[:k];threshold=scores[original[-1]];removed=np.setdiff1d(original,changed);added=np.setdiff1d(changed,original);assert np.all(scores[removed]==threshold) and np.all(scores[added]==threshold)
 selected=np.union1d(original,changed);cell_index=np.searchsorted(ends,selected,side='right')-1;local=selected-ends[cell_index];ids=np.empty(len(selected),'u4');exact=np.empty(len(selected),'i8')
 for j in np.unique(cell_index):
  mask=cell_index==j;c=int(cells[j]);off=int(offsets[c])*4096
  with open(rawpaths[c%2],'rb') as f:f.seek(off);records=np.fromfile(f,dtype=dt,count=int(counts[c]))
  selected_records=records[local[mask]];ids[mask]=selected_records['id'];delta=selected_records['v'].astype('i4')-qbytes.astype('i4');exact[mask]=(delta*delta).sum(axis=1,dtype='i8')
 def evaluate(positions,virtual):
  lookup=np.searchsorted(selected,positions);top=lookup[np.lexsort((ids[lookup],exact[lookup]))[:10]];j=np.searchsorted(ends,positions,side='right')-1;c=cells[j];local=(newrank[positions] if virtual else positions)-ends[j];addresses=(c%2).astype('i8')*(1<<50)+offsets[c].astype('i8')*4096+local.astype('i8')*132
  return dict(strict_id_recall=float(np.isin(ids[top],truth[:10]).mean()),distance_threshold_recall=float(np.count_nonzero(exact[top]<=tau)/10),top10_ids=ids[top].tolist(),top10_integer_distances=exact[top].tolist(),selected_original_ids_sha256=sha(ids[lookup]),page_model=page_stats(addresses)),addresses
 old_eval,old_addr=evaluate(original,False);new_eval,new_addr=evaluate(changed,True);entry.update(reselection_executed=True,selected_boundary_replacements=len(removed),threshold=float(threshold),all_boundary_ties=int(np.count_nonzero(scores==threshold)),original=old_eval,virtual_coreordered=new_eval);results[str(bits)]=entry
 np.savez_compressed(D/f'physical_ties_{bits}b.npz',original_positions=original,virtual_selected_original_positions=changed,virtual_selected_new_positions=newrank[changed],original_addresses=old_addr,virtual_addresses=new_addr,removed_original_positions=removed,added_original_positions=added)
 print(json.dumps(dict(bits=bits,sha_exact=True,replacements=len(removed),old_recall=old_eval['strict_id_recall'],new_recall=new_eval['strict_id_recall'])),flush=True)
obj=dict(qid=qid,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),results=results,wall_seconds=time.perf_counter()-started,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='CPU-only virtualco-reorder tie audit gated by ENTIRE nativeV6scoreSHA. Exact per-record score identity on original order established only when hash passes; then score permutation plus newinputrank selects virtual code-order candidates. CPUinteger raw(distance,originalID) quality. No physical code/raw file rewrite or GPUneworder timing; no confirmation access.')
(O/'geometry_q1793_tie_audit.json').write_text(json.dumps(obj,indent=2))

"""Validation-only virtual geometry control. No physical corpus rewrite or query fitting.
Rule P_c applies independently to every cell; materializes only q1793's routed cells.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import hashlib,json,socket,time,resource
import numpy as np
from legacy_simulate import simulate
assert socket.gethostname()=='kexin-server'
ROOT=Path(__file__).resolve().parent;O=ROOT/'resident6';B=Path('/data/bigann1b-gate');D=O/'geometry_q1793';D.mkdir(exist_ok=True);LEAF=31

def sha(a):return hashlib.sha256(a.tobytes()).hexdigest()
def geometry(vectors,original_ids):
 # Same recursive maximum-variance balanced-axis family as geometry_general.py.
 # uint8 exact integer moments avoid floating variance ties and overflow in x*x.
 n=len(vectors);assert n*n*65025<np.iinfo(np.int64).max
 def split(ids):
  size=len(ids)
  if size<=LEAF:return ids[np.argsort(original_ids[ids],kind='stable')]
  sums=np.zeros(128,'i8');squares=np.zeros(128,'i8')
  for lo in range(0,size,65536):
   block=vectors[ids[lo:lo+65536]]
   sums+=block.sum(axis=0,dtype='i8');squares+=np.square(block,dtype=np.uint16).sum(axis=0,dtype='i8')
  variance_numerator=size*squares-sums*sums;axis=int(variance_numerator.argmax())
  order=np.lexsort((original_ids[ids],vectors[ids,axis]));ordered=ids[order];middle=max(LEAF,(size//(2*LEAF))*LEAF)
  return np.r_[split(ordered[:middle]),split(ordered[middle:])]
 perm=split(np.arange(n,dtype='i4'));del split
 assert np.array_equal(np.sort(perm),np.arange(n,dtype='i4'));return perm

def page_stats(addresses):
 masks={};used=0;crossings=0
 for start in map(int,addresses):
  left=132;a=start;crossings+=int(a%4096+left>4096)
  while left:
   page,off=divmod(a,4096);take=min(left,4096-off);mask=((1<<((off+take+63)//64))-1)^((1<<(off//64))-1);masks[page]=masks.get(page,0)|mask;used+=take;a+=take;left-=take
 request={p:mask.bit_count()*64 for p,mask in masks.items()};assert used==len(addresses)*132
 return dict(records=len(addresses),crossing_records=crossings,pages=len(request),record_bytes=used,full_output_bytes=len(request)*4096,sector_output_bytes=sum(request.values()),full_output_model=simulate([request],banks=256,channels=16,tr=2.72,cbw=24000.,slots=2,full=True,outstanding=32))

# Source candidates are previously generated validation outputs, never confirmation.
paths={4:O/'full_native_qualified16_4b_r200000_q1793.npz',6:O/'full_native_qualified16_6b_r50000_q1793.npz'}
traces={bits:dict(np.load(p)) for bits,p in paths.items()};cells=traces[4]['cells'];ends=traces[4]['ends'];assert np.array_equal(cells,traces[6]['cells']) and np.array_equal(ends,traces[6]['ends']);assert int(traces[4]['query_id'])==1793 and int(traces[6]['query_id'])==1793
layout=np.load(B/'imi-layout.npz');counts=layout['counts'];offsets=layout['offsets'];assert np.array_equal(np.diff(ends),counts[cells]);rawpaths=[B/'imi-runs/cells.bin',Path('/home/kexin/bigann1b-imi-runs/cells.bin')];dt=np.dtype([('id','<u4'),('v','u1',128)])
new_addresses={bits:np.empty_like(z['raw_addresses']) for bits,z in traces.items()};new_positions={bits:np.empty_like(z['positions']) for bits,z in traces.items()};selected_ids={bits:np.empty(len(z['positions']),'u4') for bits,z in traces.items()};route_indexes={bits:np.searchsorted(ends,z['positions'],side='right')-1 for bits,z in traces.items()};rows=[];started=time.perf_counter()
provenance={str(p):dict(bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in [B/'imi-layout.npz',*rawpaths,*paths.values()]};layout_sha256=hashlib.sha256((B/'imi-layout.npz').read_bytes()).hexdigest()
for route_index,c0 in enumerate(cells):
 c=int(c0);n=int(counts[c]);off=int(offsets[c])*4096;t=time.perf_counter()
 with open(rawpaths[c%2],'rb') as source:source.seek(off);records=np.fromfile(source,dtype=dt,count=n)
 read_seconds=time.perf_counter()-t;assert len(records)==n and len(np.unique(records['id']))==n
 t=time.perf_counter();perm=geometry(records['v'],records['id']);elapsed=time.perf_counter()-t;inverse=np.empty(n,'i4');inverse[perm]=np.arange(n,dtype='i4');assert np.array_equal(perm[inverse],np.arange(n,dtype='i4'));np.save(D/f'cell{c}_new_to_old.npy',perm)
 for bits,z in traces.items():
  mask=route_indexes[bits]==route_index;old_local=z['positions'][mask]-ends[route_index];new_local=inverse[old_local];assert np.array_equal(perm[new_local],old_local)
  expected=c%2*(1<<50)+off+old_local*132;assert np.array_equal(expected,z['raw_addresses'][mask]);selected_ids[bits][mask]=records['id'][old_local];assert np.array_equal(records['id'][perm[new_local]],selected_ids[bits][mask]);new_addresses[bits][mask]=c%2*(1<<50)+off+new_local.astype('i8')*132;new_positions[bits][mask]=ends[route_index]+new_local
 row=dict(cell=c,vectors=n,read_record_bytes=n*132,read_seconds=read_seconds,geometry_seconds=elapsed,permutation_sha256=sha(perm),max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);rows.append(row)
 if route_index%16==0:print(json.dumps(dict(progress=route_index+1,total=len(cells),latest=row)),flush=True)
 del records,perm,inverse
results={}
for bits,z in traces.items():
 results[str(bits)]=dict(requested_R=200000 if bits==4 else 50000,actual_R=len(z['positions']),fixed_record_ids_preserved=True,original_selected_ids_sha256=sha(selected_ids[bits]),original=page_stats(z['raw_addresses']),virtual_geometry=page_stats(new_addresses[bits]),old_addresses_sha256=sha(z['raw_addresses']),new_addresses_sha256=sha(new_addresses[bits]))
 np.savez_compressed(D/f'fixed_candidates_{bits}b.npz',original_positions=z['positions'],new_positions=new_positions[bits],original_ids=selected_ids[bits],old_addresses=z['raw_addresses'],new_addresses=new_addresses[bits],cells=cells,ends=ends)
obj=dict(qid=1793,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),legacy_model_sha256=hashlib.sha256((ROOT/'legacy_simulate.py').read_bytes()).hexdigest(),source_trace_sha256={str(b):hashlib.sha256(p.read_bytes()).hexdigest() for b,p in paths.items()},rule='percell recursive largest exact coordinate variance, lowest-axis tie, stable(value,originalID) split, balanced multiple31, leaf originalID order',cell_rows=rows,materialized_cells=len(rows),materialized_vectors=int(counts[cells].sum()),corpus_vectors=int(counts.sum()),wall_seconds=time.perf_counter()-started,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,results=results,physical_codeorder_reselection_executed=False,quality_scope='Fixed originalGPUcandidate IDs relocated only; logical rawcandidate set unchanged. No newphysicaltopR tie contract tested; no matchedquality deployment claim.',deployment_scope='Offline percell virtual permutations only; globalbase-only rule exists but all1Bpermutations/files notmaterialized. Deploymustco-reorderactualcodeplanesand132Brawrecords toretainimplicitoffsets; offline mapnotfreeGPUresidentmetadata. Samecelloffset/count/padding,fileparity; allcrosspagescharged. No physicalrewrite/buildtime/E2Eclaim.')
assert provenance=={str(p):dict(bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in [B/'imi-layout.npz',*rawpaths,*paths.values()]}
obj.update(file_provenance=provenance,layout_sha256=layout_sha256,split_rule='max(31,floor(n/62)*31): floor-multiple31 near half, not nearest-balanced multiple')
(O/'geometry_q1793_summary.json').write_text(json.dumps(obj,indent=2));print(json.dumps({k:v for k,v in obj.items() if k!='cell_rows'}),flush=True)

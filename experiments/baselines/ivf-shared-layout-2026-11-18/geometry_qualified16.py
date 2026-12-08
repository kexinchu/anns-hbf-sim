"""Frozen base-only geometry extension to the fixed16 qualified validation queries.
CPU-only virtual diagnostic, never confirmation. Exact native-score SHA gates reselection.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import ast,json,hashlib,time,socket,resource
import numpy as np
from legacy_simulate import simulate
assert socket.gethostname()=='kexin-server'
ROOT=Path(__file__).resolve().parent;O=ROOT/'resident6';B=Path('/data/bigann1b-gate');D=O/'geometry_qualified16';D.mkdir(exist_ok=True);C=D/'cell_cache';C.mkdir(exist_ok=True)
def sha(a):return hashlib.sha256(a.tobytes()).hexdigest()
def filehash(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def atomic(path,obj):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(path)
def readrow(path,index,dtype,width):
 with open(path,'rb') as f:f.seek(8+index*np.dtype(dtype).itemsize*width);a=np.fromfile(f,dtype=dtype,count=width)
 assert len(a)==width;return a
frozen_geo=json.loads((O/'geometry_q1793_summary.json').read_text());frozen_ties=json.loads((O/'geometry_q1793_tie_audit.json').read_text());geo_source=ROOT/'geometry_1b_q1793.py';assert filehash(geo_source)==frozen_geo['source_sha256']
tree=ast.parse(geo_source.read_text());functions=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in ('geometry','page_stats')];assert len(functions)==2
namespace=dict(np=np,LEAF=31,simulate=simulate);exec(compile(ast.Module(body=functions,type_ignores=[]),str(geo_source),'exec'),namespace);geometry=namespace['geometry'];page_stats=namespace['page_stats'];function_hash=hashlib.sha256(ast.dump(ast.Module(body=functions,type_ignores=[]),include_attributes=False).encode()).hexdigest()
layout_path=B/'imi-layout.npz';layout_hash=filehash(layout_path);layout=np.load(layout_path);counts,offsets=layout['counts'],layout['offsets'];centers=np.load(B/'imi-centers.npz')['centers'];starts=[np.r_[0,np.cumsum(counts[i::2])] for i in (0,1)];rawpaths=[B/'imi-runs/cells.bin',Path('/home/kexin/bigann1b-imi-runs/cells.bin')];dt=np.dtype([('id','<u4'),('v','u1',128)])
codepaths={4:[B/'imi-runs/residual-filter.bin',Path('/home/kexin/bigann1b-imi-runs/residual-filter.bin')],6:[O/'full_pq8x6_file0.bin',O/'full_pq8x6_file1.bin']};widths={4:200000,6:50000};books={4:np.load(B/'residual-filter-subcenters.npy').reshape(8,16,16),6:np.load(O/'pq8x6_centroids_canonical.npy').reshape(8,64,16)}
native_paths={bits:O/f'gpu_full_resident_qualified16_{bits}b_r{r}.json' for bits,r in widths.items()};native={bits:json.loads(p.read_text()) for bits,p in native_paths.items()};qids=[r['qid'] for r in native[4]['rows']];assert len(qids)==16 and len(set(qids))==16 and 1793 in qids and all(0<=q<2000 for q in qids);assert qids==[r['qid'] for r in native[6]['rows']]
references={bits:{r['qid']:r for r in n['rows']} for bits,n in native.items()}
for bits in (4,6):assert sha(books[bits])==native[bits]['codebook_sha256']
inputs=[layout_path,B/'imi-centers.npz',B/'query.bin',B/'gt.bin',B/'base.bin',*rawpaths,*codepaths[4],*codepaths[6],*native_paths.values()]
def provenance():return {str(p):dict(bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in inputs}
prov=provenance();config=dict(source_sha256=filehash(Path(__file__)),frozen_geometry_source_sha256=filehash(geo_source),geometry_functions_sha256=function_hash,layout_sha256=layout_hash,native_json_sha256={str(b):filehash(p) for b,p in native_paths.items()},qids=qids,widths={str(k):v for k,v in widths.items()},file_provenance=prov,legacy_model_sha256=filehash(ROOT/'legacy_simulate.py'))
cachefile=D/'cache_manifest.json';cache_contract=dict(layout_sha256=layout_hash,geometry_functions_sha256=function_hash,frozen_geometry_source_sha256=filehash(geo_source),raw_provenance={str(p):prov[str(p)] for p in rawpaths})
cache=json.loads(cachefile.read_text()) if cachefile.exists() else dict(contract=cache_contract,cells={});assert cache['contract']==cache_contract
# Seed exact prior diagnostic permutations; no query-conditioned cache fitting.
for row in frozen_geo['cell_rows']:
 c=int(row['cell']);key=str(c);src=O/'geometry_q1793'/f'cell{c}_new_to_old.npy';p=np.load(src);assert len(p)==int(counts[c]) and sha(p)==row['permutation_sha256'];target=C/f'cell{c}.npy'
 if not target.exists():os.link(src,target)
 if key not in cache['cells']:cache['cells'][key]=dict(cell=c,count=len(p),permutation_sha256=sha(p),read_record_bytes=row['read_record_bytes'],read_seconds=row['read_seconds'],geometry_seconds=row['geometry_seconds'],origin='prior_q1793')
atomic(cachefile,cache)
resultfile=D/'results.json';result=json.loads(resultfile.read_text()) if resultfile.exists() else dict(config=config,queries=[]);assert result['config']==config;done={r['qid'] for r in result['queries']}

def inverse_for(c):
 key=str(c);n=int(counts[c]);target=C/f'cell{c}.npy';created=False
 if key not in cache['cells']:
  t=time.perf_counter()
  with open(rawpaths[c%2],'rb') as f:f.seek(int(offsets[c])*4096);records=np.fromfile(f,dtype=dt,count=n)
  read_s=time.perf_counter()-t;assert len(records)==n and len(np.unique(records['id']))==n;t=time.perf_counter();p=geometry(records['v'],records['id']);geo_s=time.perf_counter()-t;np.save(target,p);cache['cells'][key]=dict(cell=c,count=n,permutation_sha256=sha(p),read_record_bytes=n*132,read_seconds=read_s,geometry_seconds=geo_s,origin='extension');created=True
 else:p=np.load(target)
 entry=cache['cells'][key];assert entry['cell']==c and entry['count']==n and len(p)==n and sha(p)==entry['permutation_sha256'];assert np.array_equal(np.sort(p),np.arange(n,dtype='i4'));inverse=np.empty(n,'i4');inverse[p]=np.arange(n,dtype='i4');assert np.array_equal(p[inverse],np.arange(n,dtype='i4'));return inverse,created

def native_emulation(bits,q,cells,ends):
 scores=np.empty(int(ends[-1]),'f4')
 for j,c0 in enumerate(cells):
  c=int(c0);size=int(counts[c]);coarse=np.r_[centers[0,c//1024],centers[1,c%1024]];residual=(q-coarse).reshape(8,16);table=np.zeros((8,1<<bits),'f4')
  # Identical to audited q1793 CPU emulation: no FMA;16 float32 LUT sums,8 ADC sums.
  for dim in range(16):d=books[bits][:,:,dim]-residual[:,dim,None];table+=d*d
  with open(codepaths[bits][c%2],'rb') as f:f.seek(int(starts[c%2][c//2])*bits);code=np.fromfile(f,dtype='u1',count=size*bits).reshape(size,bits)
  s=np.zeros(size,'f4')
  for sub in range(8):
   bit=sub*bits;byte=bit//8;shift=bit%8;label=code[:,byte].astype('u2')>>shift
   if shift+bits>8:label|=code[:,byte+1].astype('u2')<<(8-shift)
   s+=table[sub,label&((1<<bits)-1)]
  scores[ends[j]:ends[j+1]]=s
 return scores

def select(scores,tiekeys,k):
 threshold=np.partition(scores,k-1)[k-1];lower=np.flatnonzero(scores<threshold);ties=np.flatnonzero(scores==threshold);tie_order=np.argsort(tiekeys[ties],kind='stable');selected=np.r_[lower,ties[tie_order[:k-len(lower)]]];assert len(selected)==k;return np.sort(selected),threshold,len(ties)

def address(positions,cells,ends,newrank=None):
 j=np.searchsorted(ends,positions,side='right')-1;c=cells[j];rank=positions if newrank is None else newrank[positions];return (c%2).astype('i8')*(1<<50)+offsets[c].astype('i8')*4096+(rank-ends[j]).astype('i8')*132

def quality(pos,union,ids,distances,truth,tau):
 where=np.searchsorted(union,pos);top=where[np.lexsort((ids[where],distances[where]))[:10]]
 return dict(strict_id_recall=float(np.isin(ids[top],truth[:10]).mean()),distance_threshold_recall=float(np.count_nonzero(distances[top]<=tau)/10),top10_ids_sha256=sha(ids[top]),top10_distances_sha256=sha(distances[top]))

started=time.perf_counter()
for qi in qids:
 if qi in done:continue
 assert provenance()==prov;t0=time.perf_counter();traces={b:dict(np.load(O/f'full_native_qualified16_{b}b_r{r}_q{qi}.npz')) for b,r in widths.items()};cells=traces[4]['cells'];ends=traces[4]['ends'];assert np.array_equal(cells,traces[6]['cells']) and np.array_equal(ends,traces[6]['ends']) and np.array_equal(np.diff(ends),counts[cells]);n=int(ends[-1]);newrank=np.empty(n,'i4');created=0
 for j,c0 in enumerate(cells):inverse,new=inverse_for(int(c0));newrank[ends[j]:ends[j+1]]=ends[j]+inverse;created+=int(new)
 atomic(cachefile,cache);models={};selections={};scores_hashes={};traceoutput=dict(cells=cells,ends=ends,qid=qi)
 qbytes=readrow(B/'query.bin',qi,'u1',128);q=qbytes.astype('f4');truth=readrow(B/'gt.bin',qi,'<u4',100);gv=readrow(B/'base.bin',int(truth[9]),'u1',128);tau=int(((gv.astype('i4')-qbytes.astype('i4'))**2).sum(dtype='i8'))
 for bits,R in widths.items():
  z=traces[bits];assert int(z['query_id'])==qi;positions=z['positions'];assert len(positions)==min(R,n);oldaddr=address(positions,cells,ends);assert np.array_equal(oldaddr,z['raw_addresses']);fixed_newaddr=address(positions,cells,ends,newrank);entry=dict(requested_R=R,actual_R=len(positions),fixed_original=page_stats(oldaddr),fixed_relocated=page_stats(fixed_newaddr),source_trace_sha256=filehash(O/f'full_native_qualified16_{bits}b_r{R}_q{qi}.npz'))
  scores=native_emulation(bits,q,cells,ends);score_hash=sha(scores);reference=references[bits][qi];entry.update(score_sha256=score_hash,reference_score_sha256=reference['scores_sha256'],entire_native_scores_exact=score_hash==reference['scores_sha256']);models[str(bits)]=entry
  if not entry['entire_native_scores_exact']:
   entry.update(reselection_executed=False,failure='Entire native score SHA mismatch; no tolerance fallback');del scores;continue
  original,threshold,nties=select(scores,np.arange(n,dtype='i4'),len(positions));assert np.array_equal(original,np.sort(positions));changed,newthreshold,_=select(scores,newrank,len(positions));assert threshold==newthreshold;removed=np.setdiff1d(original,changed);added=np.setdiff1d(changed,original);assert np.all(scores[removed]==threshold) and np.all(scores[added]==threshold)
  entry.update(reselection_executed=True,threshold=float(threshold),threshold_ties=nties,boundary_replacements=len(removed),virtual_coreordered=page_stats(address(changed,cells,ends,newrank)));selections[bits]=(original,changed);traceoutput[f'{bits}b_original_positions']=original;traceoutput[f'{bits}b_virtual_original_positions']=changed;traceoutput[f'{bits}b_virtual_new_positions']=newrank[changed];traceoutput[f'{bits}b_old_addresses']=address(original,cells,ends);traceoutput[f'{bits}b_virtual_addresses']=address(changed,cells,ends,newrank);del scores
 if selections:
  union=np.unique(np.concatenate([s for pair in selections.values() for s in pair]));j=np.searchsorted(ends,union,side='right')-1;local=union-ends[j];ids=np.empty(len(union),'u4');exact=np.empty(len(union),'i8')
  for jj in np.unique(j):
   c=int(cells[jj]);mask=j==jj
   with open(rawpaths[c%2],'rb') as f:f.seek(int(offsets[c])*4096);records=np.fromfile(f,dtype=dt,count=int(counts[c]))
   selected=records[local[mask]];ids[mask]=selected['id'];delta=selected['v'].astype('i4')-qbytes.astype('i4');exact[mask]=(delta*delta).sum(axis=1,dtype='i8')
  for bits,(original,changed) in selections.items():
   entry=models[str(bits)];entry['original_quality']=quality(original,union,ids,exact,truth,tau);entry['virtual_quality']=quality(changed,union,ids,exact,truth,tau);entry['final_top10_identical']=entry['original_quality']['top10_ids_sha256']==entry['virtual_quality']['top10_ids_sha256'] and entry['original_quality']['top10_distances_sha256']==entry['virtual_quality']['top10_distances_sha256']
 np.savez_compressed(D/f'q{qi}.npz',**traceoutput);result['queries'].append(dict(qid=qi,n=n,new_cells_constructed=created,route_cells_sha256=sha(cells),models=models,wall_seconds=time.perf_counter()-t0,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss));atomic(resultfile,result);print(json.dumps(dict(qid=qi,completed=len(result['queries']),new_cells=created,sha_pass={b:r['entire_native_scores_exact'] for b,r in models.items()},fixed_pages={b:[r['fixed_original']['pages'],r['fixed_relocated']['pages']] for b,r in models.items()})),flush=True)
assert provenance()==prov;assert len(result['queries'])==16
aggregate={}
for bits in (4,6):
 rows=[r['models'][str(bits)] for r in result['queries']];complete=all(r['entire_native_scores_exact'] and r['reselection_executed'] for r in rows)
 def stats(key):return dict(mean_pages=float(np.mean([r[key]['pages'] for r in rows])),total_pages=int(sum(r[key]['pages'] for r in rows)),mean_service_us=float(np.mean([r[key]['full_output_model']['service_us'] for r in rows])))
 out=dict(queries=16,all_score_sha_gates_pass=complete,fixed_original=stats('fixed_original'),fixed_relocated=stats('fixed_relocated'),fixed_service_improved_queries=sum(r['fixed_relocated']['full_output_model']['service_us']<r['fixed_original']['full_output_model']['service_us'] for r in rows))
 if complete:out.update(virtual_coreordered=stats('virtual_coreordered'),total_boundary_replacements=sum(r['boundary_replacements'] for r in rows),unchanged_top10_queries=sum(r['final_top10_identical'] for r in rows),original_mean_recall=float(np.mean([r['original_quality']['strict_id_recall'] for r in rows])),virtual_mean_recall=float(np.mean([r['virtual_quality']['strict_id_recall'] for r in rows])),original_fraction_ge09=float(np.mean([r['original_quality']['strict_id_recall']>=.9 for r in rows])),virtual_fraction_ge09=float(np.mean([r['virtual_quality']['strict_id_recall']>=.9 for r in rows])))
 aggregate[str(bits)]=out
entries=list(cache['cells'].values());summary=dict(config=config,aggregate=aggregate,coverage=dict(cells=len(entries),vectors=sum(e['count'] for e in entries),raw_record_bytes=sum(e['read_record_bytes'] for e in entries),prior_seed_cells=sum(e['origin']=='prior_q1793' for e in entries),new_cells=sum(e['origin']=='extension' for e in entries),total_record_read_seconds=sum(e['read_seconds'] for e in entries),total_geometry_seconds=sum(e['geometry_seconds'] for e in entries)),extension_wall_seconds=time.perf_counter()-started,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='Fixed16existingvalidationqueries only; frozenbase-onlygeometry; offlinecellcache. Fixed-IDrelocation and exact-native-score-SHA-gated virtualco-permutationquality separated. No heldoutgeneralization, fullphysicalrewrite, GPUneworder timing, residentaddressmap, HBFhardware orE2E claim; confirmation untouched.')
atomic(D/'summary.json',summary);print(json.dumps(summary),flush=True)

"""CPU-only actual-set parity/raw/HBF audit for terminal uniform64 runs."""
import os,socket
os.environ['OPENBLAS_NUM_THREADS']='1'
assert socket.gethostname()=='kexin-server'
from pathlib import Path
import argparse,json,hashlib,time
import numpy as np
from legacy_simulate import simulate
p=argparse.ArgumentParser();p.add_argument('--directories',nargs='+',required=True);p.add_argument('--tag',required=True);a=p.parse_args();ROOT=Path('/home/kexin/ivf-shared-layout-2026-11-18');B=Path('/data/bigann1b-gate');M=ROOT/'resident8/ordinary_entrypoint_performance_membership.json'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(M)=='3e23745508090c364f3852081120fea51738619e088c5fde8b5425c985bb1020';membership=json.loads(M.read_text());qids=membership['uniform_query_ids'];assert len(qids)==len(set(qids))==64;assert not set(qids)&set(membership['stress_query_ids']);modelhash=sha(ROOT/'legacy_simulate.py');assert modelhash=='bb12dea9e2b842c150ea4350d5e7cff528cdcdc63eb663357ee623f704103fc3'
routes=np.load(ROOT/'resident6/validation2000_routes.npz');m=np.load(B/'imi-layout.npz');counts,offsets=m['counts'],m['offsets'];sources=json.loads((ROOT/'resident8/full_pq8x8_complete.json').read_text())['sources'];raw=[]
for src in sources:
 path=Path(src['path']);assert path.stat().st_size==src['bytes'] and path.stat().st_mtime_ns==src['mtime_ns'];x=np.memmap(path,'u1','r');assert hashlib.sha256(x[:1048576]).hexdigest()==src['first1MiB_sha256'];raw.append(x)
dt=np.dtype([('id','<u4'),('v','u1',128)]);queries=np.memmap(B/'query.bin','u1','r',offset=8,shape=(2000,128));gt=np.memmap(B/'gt.bin','<u4','r',offset=8,shape=(2000,100));base=np.memmap(B/'base.bin','u1','r',offset=8,shape=(1000000000,128));t0=time.monotonic();cache={};details={};summaries={};score_cache={}
prior_path=ROOT/'resident8/ordinary_uniform64_audit_custom6_custom8/per_query.json';prior=json.loads(prior_path.read_text());prior_count=0
for directory,data in prior.items():
 bits=6 if '_6_' in directory else 8;D=ROOT/f'resident{bits}'/directory;assert sha(D/'results.json')==data['result_sha256']
 for row in data['rows']:
  if row['repeat']!=0:continue
  z=np.load(D/f"q{row['qid']}_pass0.npz");pos=z['positions'];assert hashlib.sha256(pos.tobytes()).hexdigest()==row['positions_sha256'];cost={k:row[k] for k in ['strict_recall','distance_recall','raw_pages','hbf_service_us','resource_lb_us','max_bank_pages','selected_original_ids_sha256']};cache[(row['qid'],row['positions_sha256'])]=(pos.copy(),cost);prior_count+=1
assert prior_count==128
for directory in a.directories:
 D=Path(directory);r=json.loads((D/'results.json').read_text());assert r['complete'];c=r['config'];assert c['phase']=='sample64' and c['qids']==qids and c['manifest_sha256']==sha(M);assert c['frozen_routes_sha256']==sha(ROOT/'resident6/validation2000_routes.npz');bits=int(c['bits']);width=50000 if bits==6 else 20000;assert bits in [6,8] and c['widths']==[width];assert len(r['rows'])==192;seen=set();report=[]
 for row in r['rows']:
  qi=int(row['qid']);repeat=int(row['repeat']);assert qi in qids and repeat in [0,1,2] and (qi,repeat) not in seen;seen.add((qi,repeat));z=np.load(D/f'q{qi}_pass{repeat}.npz');assert int(z['query_id'])==qi;cells=z['cells'];ends=z['ends'];pos=z['positions'];assert np.array_equal(cells,routes['probes'][qi]);assert np.array_equal(ends,np.r_[0,np.cumsum(counts[cells])]);assert pos.dtype==np.dtype('i4') and len(pos)==min(width,int(ends[-1])) and np.all(np.diff(pos)>0) and pos.min()>=0 and pos.max()<ends[-1];h=hashlib.sha256(pos.tobytes()).hexdigest();assert h==row['positions_i32_sha256'];reference_equal=None
  if bits==8:
   ref=membership['references'][str(qi)];assert sha(ref['npz_path'])==ref['npz_sha256'];rz=np.load(ref['npz_path']);reference_equal=bool(np.array_equal(pos,rz['positions']) and np.array_equal(cells,rz['cells']) and np.array_equal(ends,rz['ends']));assert bool(row['candidate_set_equal'])==reference_equal
  assert c['method']=='cuvs'
  for flag in ['native_selected_score_bits_equal','unique_k_and_range','all_strictly_lower_retained','threshold_only_differences']:assert row[flag]
  skey=(bits,qi)
  if skey not in score_cache:
   ref=c['cpu_score_references'][str(qi)];assert sha(ref['path'])==ref['file_sha256'];scores=np.load(ref['path'],mmap_mode='r');assert hashlib.sha256(scores.tobytes()).hexdigest()==ref['sha256'];assert len(scores)==ends[-1] and np.isfinite(scores).all();threshold=float(np.partition(scores,width-1)[width-1]);assert threshold==ref['threshold'];below=np.flatnonzero(scores<threshold);ties=np.flatnonzero(scores==threshold);assert len(below)==ref['strict_less_count'];stable=np.sort(np.r_[below,ties[:width-len(below)]]).astype('i4');reference_path=ROOT/f'resident{bits}'/f'ordinary_serving_sample64_{bits}_custom_v1'/f'q{qi}_pass0.npz';assert np.array_equal(stable,np.load(reference_path)['positions']);score_cache[skey]=(scores,threshold,below,stable)
  scores,threshold,below,stable=score_cache[skey];assert threshold==row['threshold'];assert not len(np.setdiff1d(below,pos)) and np.all(scores[pos]<=threshold);removed=np.setdiff1d(stable,pos);added=np.setdiff1d(pos,stable);assert np.all(scores[removed]==threshold) and np.all(scores[added]==threshold);assert len(removed)==len(added)==row['boundary_replacements'];reference_equal=bool(np.array_equal(pos,stable));assert reference_equal==bool(row['candidate_set_equal'])
  key=(qi,h);reused=key in cache
  if reused:
   assert np.array_equal(pos,cache[key][0]);cost=cache[key][1]
  else:
   group=np.searchsorted(ends,pos,side='right')-1;local=pos-ends[group];selected_cells=cells[group];addresses=(selected_cells%2).astype('i8')*(1<<50)+offsets[selected_cells].astype('i8')*4096+local*132;ids=np.empty(len(pos),'u4');ex=np.empty(len(pos),'i4');q=queries[qi].astype('i4')
   for j in np.unique(group):
    mask=group==j;cell=int(cells[j]);off=int(offsets[cell])*4096;rec=raw[cell%2][off:off+int(counts[cell])*132].view(dt)[local[mask]];ids[mask]=rec['id'];ex[mask]=np.square(rec['v'].astype('i4')-q).sum(1)
   assert np.all(ids<1000000000) and len(np.unique(ids))==len(ids);best=np.lexsort((ids,ex))[:10];threshold=int(np.square(base[gt[qi,9]].astype('i4')-q).sum());pg=addresses//4096;cross=addresses%4096+132>4096;pages=np.unique(np.r_[pg,pg[cross]+1]);sim=simulate([{int(p):4096 for p in pages}],banks=256,channels=16,tr=2.72,cbw=24000.,slots=2,full=True,outstanding=32);assert sim['senses']==len(pages)
   cost=dict(strict_recall=float(np.isin(ids[best],gt[qi,:10]).mean()),distance_recall=float((ex[best]<=threshold).mean()),raw_pages=len(pages),hbf_service_us=sim['service_us'],resource_lb_us=sim['lb_us'],max_bank_pages=sim['max_bank'],selected_original_ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest());cache[key]=(pos.copy(),cost)
  report.append(dict(qid=qi,repeat=repeat,bits=bits,method=c['method'],positions_sha256=h,equal_to_custom_reference=reference_equal,reused_exact_same_set_raw_cost=reused,**cost))
 assert seen=={(q,repeat) for q in qids for repeat in [0,1,2]};details[D.name]=dict(result_sha256=sha(D/'results.json'),rows=report);first=[v for v in report if v['repeat']==0];assert len(first)==64;summaries[D.name]=dict(queries=64,repeats=3,all_candidate_guards_pass=True,unique_actual_sets=len({(x['qid'],x['positions_sha256']) for x in report}),same_set_all_repeats=all(len({x['positions_sha256'] for x in report if x['qid']==q})==1 for q in qids),changed_from_custom_queries=len({x['qid'] for x in report if not x['equal_to_custom_reference']}),per_pass_stats={str(rep):{k:dict(mean=float(np.mean([x[k] for x in report if x['repeat']==rep])),p95=float(np.quantile([x[k] for x in report if x['repeat']==rep],.95)),p99=float(np.quantile([x[k] for x in report if x['repeat']==rep],.99))) for k in ['strict_recall','distance_recall','raw_pages','hbf_service_us','resource_lb_us']} for rep in [0,1,2]},first_pass_stats={k:dict(mean=float(np.mean([x[k] for x in first])),p95=float(np.quantile([x[k] for x in first],.95)),p99=float(np.quantile([x[k] for x in first],.99))) for k in ['strict_recall','distance_recall','raw_pages','hbf_service_us','resource_lb_us']})
 print('audited',D.name,flush=True)
for src in sources:
 path=Path(src['path']);assert path.stat().st_size==src['bytes'] and path.stat().st_mtime_ns==src['mtime_ns']
assert sha(ROOT/'legacy_simulate.py')==modelhash
out=ROOT/'resident8'/f'ordinary_uniform64_audit_{a.tag}';out.mkdir(exist_ok=True);(out/'per_query.json').write_text(json.dumps(details,indent=2));summary=dict(scope='Uniform64 arbitrary-boundary-tie validation descriptive audit only, stress excluded; actual candidate sets, exact integerL2/originalID and fixed coldHBF model; not full-set quality qualification or measured E2E',manifest_sha256=sha(M),model_sha256=modelhash,source_sha256=sha(__file__),prior_custom_unique_sets_reused_available=prior_count,new_unique_sets_full_raw_reranked=len(cache)-prior_count,all_unique_sets_in_cache=len(cache),cpu_threshold_contract_independently_checked=True,elapsed_s=time.monotonic()-t0,results=summaries);(out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))

#!/usr/bin/env python3
"""Offline, all-engine audit of frozen selected native outputs. Never runs ANNS."""
import argparse,array,ast,csv,hashlib,json,math,mmap,struct,sys
from collections import Counter,defaultdict
from pathlib import Path

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def read_matrix(path,code):
 with open(path,'rb') as f:
  n,d=struct.unpack('<II',f.read(8));v=array.array(code);v.frombytes(f.read())
 if sys.byteorder!='little':v.byteswap()
 if len(v)!=n*d:raise ValueError(f'{path}: matrix length mismatch')
 return n,d,v
def read_truth(path):
 with open(path,'rb') as f:
  n,k=struct.unpack('<II',f.read(8));ids=array.array('I');ids.frombytes(f.read(n*k*4))
 if sys.byteorder!='little':ids.byteswap()
 if len(ids)!=n*k:raise ValueError('truncated truth IDs')
 return n,k,ids
def read_qids(path,n):
 if not path.exists():return list(range(n))
 with path.open('rb') as f:
  if f.read(6)!=b'\x93NUMPY':raise ValueError('bad NPY magic')
  v=f.read(2);size=struct.unpack('<H' if v[0]==1 else '<I',f.read(2 if v[0]==1 else 4))[0];meta=ast.literal_eval(f.read(size).decode());raw=f.read()
 if meta['fortran_order'] or meta['shape']!=(n,):raise ValueError('bad qids shape')
 dt=meta['descr'];a=array.array({'i8':'q','u8':'Q','i4':'i','u4':'I'}[dt[1:]]);a.frombytes(raw)
 if (dt[0]=='>' and sys.byteorder=='little') or (dt[0]=='<' and sys.byteorder=='big'):a.byteswap()
 if len(a)!=n:raise ValueError('qids size mismatch')
 return list(a)
def arg(case,key,default=None):
 args=case['args'];return args[args.index(key)+1] if key in args else default
def output_names(case):
 L=int(arg(case,'--L'));family=case['family']
 if family=='aisaq':return ['config.json',f'results_{L}_idx_uint32.bin',f'results_{L}_dists_float.bin']
 if family in ['starling','octopus','anchor']:return ['case.json',f'native_{L}_idx_uint32.bin',f'native_{L}_dists_float.bin']
 if family=='pipeann':return ['configuration.json',f'native.L{L}.jsonl',f'native.L{L}.meta.json']
 raise ValueError(f'unsupported engine family: {family}')
def normalized_rows(folder,case):
 names=output_names(case)
 if case['family']=='pipeann':
  rows=[json.loads(x) for x in (folder/names[1]).read_text().splitlines()]
  if [r['query_row'] for r in rows]!=list(range(len(rows))):raise ValueError('Pipe query_row missing/reordered')
  return [(r['ids'],r['distances']) for r in rows]
 ni,k,ids=read_matrix(folder/names[1],'I');nd,kd,dist=read_matrix(folder/names[2],'f')
 if (ni,k)!=(nd,kd):raise ValueError('ID/distance shape mismatch')
 return [(list(ids[i*k:(i+1)*k]),list(dist[i*k:(i+1)*k])) for i in range(ni)]
def load_phases(paths,selection_hash,selected,include_anchors,plan):
 phases=[];files=[]
 for directory in paths:
  directory=directory.resolve();manifest=json.loads((directory/'manifest.json').read_text());spec=manifest['spec']
  if spec['selection_manifest_sha256']!=selection_hash:raise ValueError('result matrix binds a different selection manifest')
  if spec['split'] not in ['test','profile']:raise ValueError('final audit only accepts test/profile matrices')
  cases=[c for c in spec['cases'] if include_anchors or c['family']!='anchor']
  for c in cases:
   if c['family']!='anchor' and c['features']['selected_key'] not in selected:raise ValueError('unknown selected key')
  for name in ['manifest.json','rows.jsonl','complete.json']:files.append(str(directory/name))
  for c in cases:
   support=['summary.json','run.json']
   if c['family']=='aisaq':
    L=int(arg(c,'--L'));support += [f'results_{L}_wrapper.csv','native/stdout.log']
    if arg(c,'--kind','timing')=='instrumented':support += [f'results_{L}_bcstats.csv']
    if '--trace-stages' in c['args']:support += [f'results_{L}_stages.csv']
   for name in output_names(c)+support:files.append(str(directory/c['id']/name))
  if not plan:
   completion=json.loads((directory/'complete.json').read_text())
   if not completion.get('complete'):raise ValueError('matrix incomplete')
   rows=[json.loads(x) for x in (directory/'rows.jsonl').read_text().splitlines()]
   if len(rows)!=len(spec['cases']) or len({r['id'] for r in rows})!=len(rows):raise ValueError('missing/duplicate matrix rows')
   lookup={r['id']:r for r in rows}
  else:lookup={}
  phases.append({'directory':directory,'spec':spec,'cases':cases,'rows':lookup})
 return phases,sorted(set(files))

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--selection',type=Path,required=True);p.add_argument('--results',type=Path,action='append',required=True)
 p.add_argument('--data-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
 p.add_argument('--data-manifest',type=Path,help='Defaults to data-root/manifest.json; binds original base when selection host has queries only')
 p.add_argument('--plan-only',action='store_true');p.add_argument('--include-anchors',action='store_true');p.add_argument('--partial',action='store_true',help='Explicit partial/tool-check audit; skips required five-test-block/counter/profile coverage')
 p.add_argument('--atol',type=float,default=0.0);p.add_argument('--rtol',type=float,default=0.0);p.add_argument('--max-errors',type=int,default=100)
 a=p.parse_args();assert a.atol>=0 and a.rtol>=0
 if a.output.exists():raise FileExistsError(a.output)
 selection=json.loads(a.selection.read_text());selection_hash=sha(a.selection)
 if len({x.resolve() for x in a.results})!=len(a.results):raise ValueError('duplicate matrix directory')
 phases,files=load_phases(a.results,selection_hash,selection['selected'],a.include_anchors,a.plan_only)
 a.output.mkdir(parents=True)
 copy_plan={'selection_file':str(a.selection.resolve()),'selection_sha256':selection_hash,'matrix_results_files':files,'common_data_required':['base.fbin','manifest.json']+sorted({x for phase in phases for x in [phase['spec']['split']+'.fbin',phase['spec']['split']+'.truth',phase['spec']['split']+'_qids.npy']}),'copy_scope':'Preserve each matrix-directory/case-id relative layout. No indices, binaries, caches or runtime libraries needed for this offline score audit.'}
 (a.output/'copy_plan.json').write_text(json.dumps(copy_plan,indent=2)+'\n')
 if a.plan_only:print(json.dumps({'complete':True,'plan_only':True,'files':len(files)}));return 0
 data_info={};datasets={}
 for phase in phases:
  split=phase['spec']['split']
  if split in datasets:continue
  qpath=a.data_root/(split+'.fbin');tpath=a.data_root/(split+'.truth');ipath=a.data_root/(split+'_qids.npy')
  for path in [qpath,tpath,ipath]:
   if not path.exists():raise FileNotFoundError(path)
   digest=sha(path);expected=selection['data_sha256'].get('data/'+path.name)
   if digest!=expected:raise ValueError(f'common data hash mismatch: {path}')
   data_info[path.name]={'path':str(path),'sha256':digest}
  nq,d,queries=read_matrix(qpath,'f');nt,kt,truth=read_truth(tpath)
  if nt!=nq or kt<10:raise ValueError('truth/query shape mismatch')
  datasets[split]=(nq,d,queries,kt,truth,read_qids(ipath,nq))
 base_path=a.data_root/'base.fbin';base_hash=sha(base_path)
 provenance_path=a.data_manifest or a.data_root/'manifest.json';provenance=json.loads(provenance_path.read_text())
 if not provenance.get('complete'):raise ValueError('dataset construction manifest incomplete')
 expected_base=selection['data_sha256'].get('data/base.fbin',provenance['outputs']['base.fbin']['sha256'])
 if base_hash!=expected_base or base_hash!=provenance['outputs']['base.fbin']['sha256']:raise ValueError('base hash differs from frozen dataset provenance')
 for name,info in data_info.items():
  if provenance['outputs'][name]['sha256']!=info['sha256']:raise ValueError('query/truth provenance and selection disagree')
 data_info['manifest.json']={'path':str(provenance_path),'sha256':sha(provenance_path)}
 data_info['base.fbin']={'path':str(base_path),'sha256':base_hash}
 reports=[];failures=[];anchor_failures=[];pair_records=[];coverage={}
 if not a.partial:
  for key,definition in selection['selected'].items():
   occurrences=[(phase['spec']['split'],arg(c,'--kind','timing'),c.get('features',{}).get('block',0)) for phase in phases for c in phase['cases'] if c.get('features',{}).get('selected_key')==key]
   tests=[x[2] for x in occurrences if x[:2]==('test','timing')];counters=[x for x in occurrences if x[:2]==('test','instrumented')];profiles=[x for x in occurrences if x[:2]==('profile','instrumented')]
   expected_counters=1 if definition['case']['family'] in ['aisaq','pipeann'] else 0
   passed=sorted(tests)==[1,2,3,4,5] and len(counters)==expected_counters and len(profiles)==1
   coverage[key]={'test_blocks':tests,'test_counter_cases':len(counters),'profile_cases':len(profiles),'complete':passed}
   if not passed:failures.append('coverage:'+key)
 reference_hashes=defaultdict(list);distance_cache={};vector_cache={}
 with base_path.open('rb') as bf:
  nb,db=struct.unpack('<II',bf.read(8));base=mmap.mmap(bf.fileno(),0,access=mmap.ACCESS_READ)
  if len(base)!=8+nb*db*4:raise ValueError('base matrix length mismatch')
  for phase_i,phase in enumerate(phases):
   split=phase['spec']['split'];nq,d,queries,kt,truth,original_ids=datasets[split]
   if d!=db:raise ValueError('base/query dimension mismatch')
   for case in phase['cases']:
    cid=case['id'];folder=phase['directory']/cid;key=case.get('features',{}).get('selected_key','anchor');kind=arg(case,'--kind','timing');block=case.get('features',{}).get('block',0)
    report={'phase_directory':str(phase['directory']),'case_id':cid,'selected_key':key,'family':case['family'],'split':split,'kind':kind,'block':block,'complete':False,'error_count':0,'errors_first_n':[]}
    perquery=[]
    def fail(detail):
     report['error_count']+=1
     if len(report['errors_first_n'])<a.max_errors:report['errors_first_n'].append(detail)
    try:
     row=phase['rows'][cid]
     if row.get('case')!=case:raise ValueError('matrix row case definition disagrees with manifest')
     if row['exit_code']!=0 or row.get('validation_error') or not row.get('asset_verification_pass',False):raise ValueError('matrix run failed validation/fingerprinting')
     run=json.loads((folder/'run.json').read_text());summary=json.loads((folder/'summary.json').read_text())
     if run['exit_code']!=0 or run.get('timed_out'):raise ValueError('native run failed')
     config=json.loads((folder/output_names(case)[0]).read_text())
     bound=selection['runtime_fingerprints'][case['fingerprint_key']];binary_path=bound['case_binding']['binary']
     expected_binary=next(x['sha256'] for x in bound['files'] if x['path']==binary_path)
     if config['binary_sha256']!=expected_binary:raise ValueError('case binary hash differs from frozen selection')
     actual_args=config.get('args',config)
     for option in ['L','width','threads','kind','method','nbr-type','mode','mem-L','cache-nodes','page-cache-pages','nodes-cache','cache-policy','vector-width','nav-percent','use-ratio']:
      expected=arg(case,'--'+option)
      if expected is None:continue
      actual=actual_args[option.replace('-','_')]
      equal=(float(actual)==float(expected)) if isinstance(actual,(int,float)) and not isinstance(actual,bool) else str(actual)==str(expected)
      if not equal:raise ValueError('case configuration mismatch for '+option)
     for role,filename in [('query',split+'.fbin'),('truth',split+'.truth')]:
      recorded=[x['sha256'] for x in bound['files'] if role in x.get('roles',[])]
      if recorded!=[data_info[filename]['sha256']]:raise ValueError('runtime fingerprint dataset mismatch')
     config_split=actual_args.get('split')
     if config_split!=split:raise ValueError('case split disagrees with matrix')
     actual_rows=normalized_rows(folder,case)
     if len(actual_rows)!=nq:raise ValueError('query count differs from common split')
     ids_hasher=hashlib.sha256(struct.pack('<II',nq,10));dist_hasher=hashlib.sha256(struct.pack('<II',nq,10));row_hashes=[]
     exact=0;max_abs=0.;max_rel=0.;valid_hash=True;recalls=[];all_integer=True
     for qi,(ids,distances) in enumerate(actual_rows):
      if len(ids)!=10 or len(distances)!=10:raise ValueError(f'{qi}: result width !=10')
      valid_ids=all(isinstance(idx,int) and not isinstance(idx,bool) and 0<=idx<nb for idx in ids)
      if not valid_ids:fail({'query_row':qi,'error':'noninteger_or_out_of_range_id','ids':ids});valid_hash=False
      if len(set(ids))!=10:fail({'query_row':qi,'error':'duplicate_ids'})
      got_dist=[float(x) for x in distances];q=queries[qi*d:(qi+1)*d];row_abs=0.;row_bad=0
      for rank,(idx,got) in enumerate(zip(ids,got_dist)):
       if not math.isfinite(got):fail({'query_row':qi,'rank':rank,'error':'nonfinite_distance'});row_bad+=1;valid_hash=False;continue
       if rank and got<got_dist[rank-1]-(a.atol+a.rtol*abs(got_dist[rank-1])):fail({'query_row':qi,'rank':rank,'error':'distances_not_sorted'})
       if not valid_ids:continue
       pair=(split,qi,idx)
       if pair not in distance_cache:
        if idx not in vector_cache:vector_cache[idx]=struct.unpack_from('<'+str(d)+'f',base,8+idx*d*4)
        v=vector_cache[idx];expected=math.fsum((float(x)-float(y))**2 for x,y in zip(q,v));integer=all(float(x).is_integer() for x in q) and all(float(y).is_integer() for y in v)
        distance_cache[pair]=(expected,integer)
       expected,integer=distance_cache[pair];all_integer&=integer
       delta=abs(got-expected);relative=delta/max(abs(expected),1e-300);row_abs=max(row_abs,delta);max_abs=max(max_abs,delta);max_rel=max(max_rel,relative)
       if got==expected:exact+=1
       if not math.isfinite(expected) or delta>a.atol+a.rtol*abs(expected):row_bad+=1;fail({'query_row':qi,'rank':rank,'vector_id':idx,'native_distance':got,'fp64_squared_l2':expected,'absolute_error':delta})
      recall=len(set(ids)&set(truth[qi*kt:qi*kt+10]))/10;recalls.append(recall)
      perquery.append({'query_row':qi,'original_query_id':original_ids[qi],'strict_recall_at_10':recall,'max_absolute_error':row_abs,'distance_mismatches':row_bad})
      if valid_ids and all(math.isfinite(x) for x in got_dist):
       ib=struct.pack('<10I',*ids);ds=struct.pack('<10f',*got_dist);ids_hasher.update(ib);dist_hasher.update(ds);row_hashes.append(hashlib.sha256(ib+ds).hexdigest())
     recall=sum(recalls)/nq
     if abs(recall-summary['recall_at_10'])>1e-10:fail({'error':'reported_recall_mismatch','recomputed':recall,'reported':summary['recall_at_10']})
     report.update(queries=nq,distances_checked=nq*10,exact_fp64_matches=exact,max_absolute_error=max_abs,max_relative_error=max_rel,all_checked_components_integer_valued=all_integer,strict_recall_at_10=recall,reported_recall_at_10=summary['recall_at_10'],binary_sha256=config['binary_sha256'],id_array_sha256=ids_hasher.hexdigest() if valid_hash else None,distance_array_sha256=dist_hasher.hexdigest() if valid_hash else None,input_files={name:sha(folder/name) for name in output_names(case)+['summary.json','run.json']})
     report['complete']=report['error_count']==0
     if valid_hash:reference_hashes[(key,split,kind)].append({'case_id':cid,'phase_directory':str(phase['directory']),'block':block,'ids':report['id_array_sha256'],'distances':report['distance_array_sha256'],'rows':row_hashes})
    except Exception as error:fail({'error':'case_audit_exception','detail':repr(error)})
    case_out=a.output/f'p{phase_i}-{cid}';case_out.mkdir()
    if perquery:
     with (case_out/'per_query.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(perquery[0]));w.writeheader();w.writerows(perquery)
    (case_out/'summary.json').write_text(json.dumps(report,indent=2)+'\n');reports.append(report)
    if not report['complete']:
     (anchor_failures if case['family']=='anchor' else failures).append(cid)
    print(json.dumps({'case':cid,'complete':report['complete'],'errors':report['error_count']}),flush=True)
  base.close()
 # Distinct outputs across timings/counters are described, never silently equated.
 variation=[]
 for (key,split,kind),rs in reference_hashes.items():
  variation.append({'selected_key':key,'split':split,'kind':kind,'cases':len(rs),'distinct_id_arrays':len({x['ids'] for x in rs}),'distinct_distance_arrays':len({x['distances'] for x in rs}),'cases_differing_from_first':[x['case_id'] for x in rs if (x['ids'],x['distances'])!=(rs[0]['ids'],rs[0]['distances'])]})
 timing_counter=[]
 for key in selection['selected']:
  ts=reference_hashes.get((key,'test','timing'),[]);cs=reference_hashes.get((key,'test','instrumented'),[])
  for t in ts:
   for c in cs:timing_counter.append({'selected_key':key,'timing_case':t['case_id'],'counter_case':c['case_id'],'identical_ids':t['ids']==c['ids'],'identical_distances':t['distances']==c['distances'],'queries_with_any_id_or_distance_difference':sum(x!=y for x,y in zip(t['rows'],c['rows']))})
 # Only the predeclared ordinary page-cache on/off controls require exact answers.
 for pair in selection.get('paired_ablations',[]):
  ck,ok=pair['cached_key'],pair['control_key']
  for split in datasets:
   for kind in ['timing','instrumented']:
    cached=reference_hashes.get((ck,split,kind),[]);off=reference_hashes.get((ok,split,kind),[])
    for c in cached:
     matches=[o for o in off if o['block']==c['block'] and o['phase_directory']==c['phase_directory']]
     equal=len(matches)==1 and (c['ids'],c['distances'])==(matches[0]['ids'],matches[0]['distances'])
     record={'cached_key':ck,'control_key':ok,'split':split,'kind':kind,'block':c['block'],'cached_case':c['case_id'],'control_case':matches[0]['case_id'] if len(matches)==1 else None,'exact_answer_equal':equal};pair_records.append(record)
     if not equal:failures.append('cache_pair:'+c['case_id'])
 final={'complete':not failures,'case_count':len(reports),'partial_audit':a.partial,'required_coverage':coverage,'failed_cases_or_pairs':failures,'anchor_audit_failures_not_selected':anchor_failures,'family_counts':dict(Counter(r['family'] for r in reports)),'total_distances_checked':sum(r.get('distances_checked',0) for r in reports),'exact_fp64_matches':sum(r.get('exact_fp64_matches',0) for r in reports),'max_absolute_error':max((r.get('max_absolute_error',0) for r in reports),default=0),'atol':a.atol,'rtol':a.rtol,'selection_sha256':selection_hash,'data':data_info,'tool_sha256':sha(__file__),'within_configuration_variation':variation,'timing_counter_comparisons':timing_counter,'required_cache_on_off_pairs':pair_records,'scope':'Offline score/ID audit only. Every selected output is independently checked against common original data/truth. Cross-engine or asynchronous timing/counter identity is not required. Only predeclared page-cache on/off controls require exact result identity. Anchors are diagnostic drift controls and are excluded from selected correctness validity even if optionally audited. No native search, NVMe measurement, performance ranking or NAND inference is performed.'}
 (a.output/'summary.json').write_text(json.dumps(final,indent=2)+'\n');return 0 if final['complete'] else 1
if __name__=='__main__':sys.exit(main())

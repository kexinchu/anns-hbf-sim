#!/usr/bin/env python3
"""Offline frozen five-block comparison; no subprocess, network, or measurements."""
import argparse,hashlib,itertools,json,math,statistics,struct
from pathlib import Path
BLOCKS=tuple(range(1,6))
def need(x,m):
 if not x:raise ValueError(m)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def quantile(v,p):
 v=sorted(v);z=p*(len(v)-1);i=int(z);return v[i]+(z-i)*(v[min(i+1,len(v)-1)]-v[i])
def paired(a,b):
 need(len(a)==len(b)==5,'requires five paired blocks');need(all(math.isfinite(x) and x>0 for x in a+b),'invalid QPS')
 boots=[statistics.median([a[i] for i in ix])/statistics.median([b[i] for i in ix]) for ix in itertools.product(range(5),repeat=5)]
 return dict(estimator='ratio_of_median_qps_with_paired_block_resampling',ratio=statistics.median(a)/statistics.median(b),block_ratios=[x/y for x,y in zip(a,b)],bootstrap_percentile95=[quantile(boots,.025),quantile(boots,.975)],bootstrap_resamples=len(boots),bootstrap_method='exact enumeration of all 5^5 ordered resamples; linear quantiles')
def options(case):
 args=case['args'];return {s:args[i+1] for i,s in enumerate(args[:-1]) if str(s).startswith('--')}
def raw_page_outputs(folder,case):
 L=options(case)['--L'];out={}
 for kind,suffix,fmt in [('ids','idx_uint32.bin','I'),('distances','dists_float.bin','f')]:
  f=folder/f'native_{L}_{suffix}';data=f.read_bytes();need(len(data)>=8,'truncated '+str(f));n,k=struct.unpack('<II',data[:8]);need((n,k)==(1024,10) and len(data)==8+4*n*k,'invalid full output shape '+str(f))
  vals=struct.unpack('<'+fmt*(n*k),data[8:])
  if kind=='ids':need(all(len(set(vals[i:i+10]))==10 and all(v<1000000 for v in vals[i:i+10]) for i in range(0,len(vals),10)),'invalid IDs')
  else:need(all(math.isfinite(v) and v>=0 for v in vals),'invalid distances')
  out[kind]=(data,sha(f))
 return out
def inspect_run(folder,row,case,fps):
 errors=[]
 try:
  need(row['case']==case and row['id']==case['id'] and row['family']==case['family'],'case binding mismatch')
  need(row['exit_code']==0 and row.get('asset_verification_pass') is True and 'validation_error' not in row and 'fingerprint_error' not in row,'failed run/asset verification')
  need(row['fingerprint_key']==case['fingerprint_key'],'fingerprint key mismatch')
  fp=fps[row['fingerprint_key']];binding=fp['case_binding'];need(binding['args']==case['args'] and binding['kind']=='timing' and binding['split']=='test','frozen args/kind/split mismatch')
  files={x['path']:x['sha256'] for x in fp['files']};need(row['adapter_sha256']==files[binding['adapter']],'adapter hash mismatch')
  cfgpath=next((folder/x for x in ['config.json','configuration.json','case.json'] if (folder/x).exists()),None);need(cfgpath is not None,'missing configuration');cfg=read(cfgpath);need(cfg['binary_sha256']==files[binding['binary']],'binary hash mismatch')
  s=read(folder/'summary.json');r=read(folder/'run.json');need(s==row['summary'],'summary differs from row');need(r['exit_code']==0 and not r['timed_out'],'monitor incomplete')
  need(s['queries']==1024 and math.isfinite(s['qps']) and s['qps']>0 and 0<=s['recall_at_10']<=1,'invalid query count/QPS/recall')
  need(r['gnu_time_peak_rss_kib']==row['peak_rss_kib'] and isinstance(row['peak_rss_kib'],(int,float)) and math.isfinite(row['peak_rss_kib']) and row['peak_rss_kib']>0,'invalid RSS')
  need(r['budget_mib']==case['budget_mib'],'monitor budget mismatch')
 except (ValueError,KeyError,TypeError,StopIteration,OSError) as e:errors.append(str(e))
 return dict(id=case['id'],block=case['features']['block'],valid=not errors,errors=errors,qps=row.get('summary',{}).get('qps') if row.get('summary') else None,recall=row.get('summary',{}).get('recall_at_10') if row.get('summary') else None,peak_rss_kib=row.get('peak_rss_kib'))
def analyze(selection_path,matrix_path,results,concurrent_load=False):
 selection=read(selection_path);matrix=read(matrix_path);manifest=read(results/'manifest.json');complete=read(results/'complete.json')
 need(matrix['split']=='test' and matrix['phase']=='-test','requires final timing test matrix')
 need(matrix['selection_manifest_sha256']==sha(selection_path),'selection hash mismatch')
 need(manifest['spec']==matrix and manifest['matrix_sha256']==sha(matrix_path),'matrix manifest mismatch')
 need(manifest['script_sha256']==selection['runner_sha256'],'runner hash mismatch');need(manifest['runtime_fingerprints']==selection['runtime_fingerprints'],'runtime fingerprints mismatch')
 cases=matrix['cases'];need(len({c['id'] for c in cases})==len(cases),'duplicate case IDs')
 rows=[json.loads(l) for l in (results/'rows.jsonl').read_text().splitlines() if l.strip()]
 need(complete.get('complete') is True and complete['cases']==len(cases)==len(rows),'incomplete matrix')
 need(len({r['id'] for r in rows})==len(rows) and {r['id'] for r in rows}=={c['id'] for c in cases},'missing/extra/duplicate results')
 need([r['id'] for r in rows]==[c['id'] for c in cases],'executed order differs from frozen order')
 byid={r['id']:r for r in rows};audits={c['id']:inspect_run(results/c['id'],byid[c['id']],c,selection['runtime_fingerprints']) for c in cases}
 groups={};anchor_cases=[]
 for c in cases:
  b=c['features']['block'];need(b in BLOCKS,'unexpected block')
  if c['family']=='anchor':anchor_cases.append(c);continue
  k=c['features']['selected_key'];need(k in selection['selected'],'unknown selected key');v=selection['selected'][k]
  need(c['args']==v['case']['args'] and c['adapter']==v['case']['adapter'] and c['family']==v['case']['family'],'selected configuration changed')
  need(c['budget_mib']==v['measurement_budget_mib'],'measurement budget changed')
  groups.setdefault(k,[]).append(c)
 need(set(groups)==set(selection['selected']),'selected configurations missing')
 need(len(anchor_cases)==10,'expected ten final anchors')
 need(len({json.dumps([c['adapter'],c['args'],c['fingerprint_key']],sort_keys=True) for c in anchor_cases})==1,'anchor configuration changed between blocks')
 need(all(c['budget_mib']==256 for c in anchor_cases),'anchor budget changed')
 anchors=[]
 for b in BLOCKS:
  cs=[c for c in anchor_cases if c['features']['block']==b];need(len(cs)==2,'expected two anchors/block')
  pre=next((c for c in cs if c['id'].endswith('-pre')),None);post=next((c for c in cs if c['id'].endswith('-post')),None);need(pre and post,'missing anchor endpoints')
  blockcases=[c for c in cases if c['features']['block']==b];need(blockcases[0]==pre and blockcases[-1]==post,'anchors do not bound block')
  x,y=audits[pre['id']],audits[post['id']];valid=x['valid'] and y['valid'];ratio=y['qps']/x['qps'] if valid else None
  anchors.append(dict(block=b,valid=valid,pre=x,post=y,post_pre_ratio=ratio,nonstationary=not valid or max(ratio,1/ratio)>1.15))
 unstable=any(x['nonstationary'] for x in anchors);pointstats={};cells=[]
 for k,cs in groups.items():
  need(len(cs)==5 and sorted(c['features']['block'] for c in cs)==list(BLOCKS),'not exactly five blocks for '+k)
  rs=sorted([audits[c['id']] for c in cs],key=lambda x:x['block']);v=selection['selected'][k];valid=all(r['valid'] for r in rs)
  pointstats[k]=dict(runs=rs,all_runs_valid=valid,qps_median=statistics.median(r['qps'] for r in rs) if valid else None,qps_range=[min(r['qps'] for r in rs),max(r['qps'] for r in rs)] if valid else None,recall_min=min(r['recall'] for r in rs) if valid else None,recall_max=max(r['recall'] for r in rs) if valid else None,peak_rss_kib_max=max(r['peak_rss_kib'] for r in rs) if valid else None)
  requirements=v.get('cells',[])+v.get('inherited_requirements',[]);need(requirements,'no quality/resource requirements '+k)
  for req in requirements:
   passes=[dict(block=r['block'],eligible=r['valid'] and r['recall']+1e-12>=req['target'] and r['peak_rss_kib']<=req['budget_mib']*1024) for r in rs]
   cells.append(dict(selected_key=k,**req,auxiliary=not bool(v.get('cells')),eligible=all(x['eligible'] for x in passes),blocks=passes))
 def ratio_result(ka,kb,eligible):
  x,y=pointstats[ka],pointstats[kb];valid=x['all_runs_valid'] and y['all_runs_valid']
  out=dict(numerator=ka,denominator=kb,eligible=eligible,all_runs_valid=valid,anchor_nonstationary=unstable,concurrent_load_flag=concurrent_load)
  if valid:out.update(paired([r['qps'] for r in x['runs']],[r['qps'] for r in y['runs']]))
  out['supported_at_least_10pct']=bool(valid and eligible and not unstable and not concurrent_load and out['bootstrap_percentile95'][0]>1.10)
  return out
 comparisons=[]
 for a,b in itertools.combinations([c for c in cells if not c['auxiliary']],2):
  if (a['threads'],a['budget_mib'],a['target'])!=(b['threads'],b['budget_mib'],b['target']) or a['family']==b['family']:continue
  for left,right in [(a,b),(b,a)]:comparisons.append(dict(cell={x:left[x] for x in ['threads','budget_mib','target']},**ratio_result(left['selected_key'],right['selected_key'],left['eligible'] and right['eligible'])))
 ablations=[]
 for pair in selection.get('paired_ablations',[]):
  ka,kb=pair['cached_key'],pair['control_key'];va,vb=selection['selected'][ka],selection['selected'][kb];oa,ob=options(va['case']),options(vb['case'])
  need(int(oa['--page-cache-pages'])>0 and ob['--page-cache-pages']=='0','invalid cache on/off options')
  expect=dict(oa);expect['--page-cache-pages']='0';need(expect==ob and va['case']['adapter']==vb['case']['adapter'],'ablation changes settings besides cache size')
  need(ka in vb.get('control_for',[]),'control parent mismatch')
  for req in va['cells']:need(req in vb['inherited_requirements'],'control lost parent requirement')
  checks=[]
  for b in BLOCKS:
   ca=next(c for c in groups[ka] if c['features']['block']==b);cb=next(c for c in groups[kb] if c['features']['block']==b)
   try:
    xa=raw_page_outputs(results/ca['id'],ca);xb=raw_page_outputs(results/cb['id'],cb)
    checks.append(dict(block=b,ids_equal=xa['ids'][0]==xb['ids'][0],distances_equal=xa['distances'][0]==xb['distances'][0],cached_hashes={k:v[1] for k,v in xa.items()},control_hashes={k:v[1] for k,v in xb.items()}))
   except (ValueError,OSError,KeyError) as e:checks.append(dict(block=b,ids_equal=False,distances_equal=False,error=str(e)))
  parity=all(x['ids_equal'] and x['distances_equal'] for x in checks)
  reqresults=[]
  for req in va['cells']:
   ca=next(c for c in cells if c['selected_key']==ka and all(c[z]==req[z] for z in req));cb=next(c for c in cells if c['selected_key']==kb and all(c[z]==req[z] for z in req))
   reqresults.append(dict(requirement=req,output_parity=parity,**ratio_result(ka,kb,ca['eligible'] and cb['eligible'] and parity)))
  ablations.append(dict(cached_key=ka,control_key=kb,full_output_parity=parity,blocks=checks,requirements=reqresults))
 return dict(schema='final-native-comparison-v1',inputs={str(p):sha(p) for p in [selection_path,matrix_path,results/'manifest.json',results/'rows.jsonl',results/'complete.json']},points=pointstats,cells=cells,anchors=anchors,anchor_nonstationary=unstable,concurrent_load_flag=concurrent_load,comparisons=comparisons,cache_ablations=ablations,limitations=['Exactly five blocks: bootstrap precision is limited; this is descriptive conditional uncertainty, not a proof of device stationarity or independence.','All blocks are retained; no anchor-based normalization, deletion or stable-subset headline. Any anchor flag or declared concurrent load blocks definitive10% claims.','No test-based reselection or quality interpolation. Any run failing target/RSS invalidates that cell. Memory is measured high-water RSS, not enforced.','Many pairwise comparisons are exploratory; intervals have no familywise multiple-comparison correction.','A difference between existing systems is not evidence of new-mechanism headroom.'])
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--selection',type=Path,required=True);p.add_argument('--matrix',type=Path,required=True);p.add_argument('--results',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--concurrent-load',action='store_true');a=p.parse_args();need(not a.output.exists(),'choose fresh output');z=analyze(a.selection,a.matrix,a.results,a.concurrent_load);a.output.write_text(json.dumps(z,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(points=len(z['points']),cells=len(z['cells']),anchor_nonstationary=z['anchor_nonstationary'],comparisons=len(z['comparisons']),cache_ablations=len(z['cache_ablations']))))
if __name__=='__main__':main()

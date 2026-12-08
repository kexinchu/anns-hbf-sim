"""One actual-query/pass paired four-path prefix report; CPU only."""
import os,socket
os.environ['OPENBLAS_NUM_THREADS']='1'
assert socket.gethostname()=='kexin-server'
from pathlib import Path
import json,hashlib,itertools,numpy as np
ROOT=Path('/home/kexin/ivf-shared-layout-2026-11-18');P=ROOT/'ordinary_serving_uniform64_summary.json';M=ROOT/'resident8/ordinary_entrypoint_performance_membership.json'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
producer=json.loads(P.read_text());manifest=json.loads(M.read_text());qids=manifest['uniform_query_ids'];assert len(qids)==64 and not set(qids)&set(manifest['stress_query_ids']);auditpaths=[ROOT/'resident8/ordinary_uniform64_audit_custom6_custom8/per_query.json',ROOT/'resident8/ordinary_uniform64_audit_cuvs_arbitrary/per_query.json'];audit={}
for p in auditpaths:audit.update(json.loads(p.read_text()))
detail=[];index={};binding={};policy={}
for key,c in producer['configs'].items():
 path=Path(c['result_path']);data=json.loads(path.read_text());name=path.parent.name;assert data['complete'] and data['config']['qids']==qids and data['config']['phase']=='sample64';assert sha(path)==c['result_sha256']==audit[name]['result_sha256'];assert c['manifest_sha256']==sha(M);ar={(r['qid'],r['repeat']):r for r in audit[name]['rows']};assert set(ar)=={(q,p) for q in qids for p in [0,1,2]};binding[key]=sha(path);policy[key]='stable score then input position' if data['config']['method']=='custom' else 'native cuVS arbitrary ADC boundary ties; exact raw integerL2 then originalID';index[key]={}
 for r in data['rows']:
  qi,repeat=r['qid'],r['repeat'];cost=ar[(qi,repeat)];assert r['positions_i32_sha256']==cost['positions_sha256'];assert cost['hbf_service_us']+1e-8>=cost['resource_lb_us'];row=dict(configuration=key,qid=qi,repeat=repeat,positions_sha256=r['positions_i32_sha256'],kind=r['kind'],P_wall_us=1000*r['wall_ms'],P_cuda_interval_us=1000*r['cuda_interval_ms'],H_us=cost['hbf_service_us'],L_us=cost['resource_lb_us'],raw_pages=cost['raw_pages'],strict_recall=cost['strict_recall'],distance_recall=cost['distance_recall']);detail.append(row);index[key][(qi,repeat)]=row
 assert len(index[key])==192
 for qi in qids:
  for field in ['wall_ms','cuda_interval_ms']:assert float(np.median([index[key][(qi,r)]['P_'+field[:-3]+'_us']/1000 for r in [0,1,2]]))==c['query_medians'][str(qi)][field]
def stats(a):
 a=np.asarray(a);return dict(mean_us=float(a.mean()),sample_p95_us=float(np.quantile(a,.95)),sample_p99_us=float(np.quantile(a,.99)))
def diff(a):
 a=np.asarray(a);margin=float(1.96*a.std(ddof=1)/np.sqrt(64));return dict(mean_us=float(a.mean()),paired_normal95_ci_us=[float(a.mean()-margin),float(a.mean()+margin)],sample_p95_us=float(np.quantile(a,.95)))
results={};perquery=[]
for scope in ['wall','cuda_interval']:
 matrices={};mean_matrices={};configs={}
 for key,rows in index.items():
  p=np.array([[rows[(q,r)]['P_'+scope+'_us'] for r in [0,1,2]] for q in qids]);h=np.array([[rows[(q,r)]['H_us'] for r in [0,1,2]] for q in qids]);lb=np.array([[rows[(q,r)]['L_us'] for r in [0,1,2]] for q in qids]);matrix=dict(P=p,H=h,L=lb,serial=p+h,ideal=np.maximum(p,lb));med={k:np.median(v,axis=1) for k,v in matrix.items()};matrices[key]=med;mean_matrices[key]={k:np.mean(v,axis=1) for k,v in matrix.items()};configs[key]=dict(per_query_three_pass_mean={k:stats(v) for k,v in mean_matrices[key].items()},per_query_three_pass_median={k:stats(v) for k,v in med.items()},per_pass={str(r):{k:stats(v[:,r]) for k,v in matrix.items()} for r in [0,1,2]},all_192_observations={k:stats(v.ravel()) for k,v in matrix.items()})
  for i,q in enumerate(qids):perquery.append(dict(configuration=key,qid=q,scope=scope,**{k:float(v[i]) for k,v in med.items()}))
 pairs={}
 for left,right in itertools.combinations(matrices,2):pairs[right+'_minus_'+left]={k:diff(matrices[right][k]-matrices[left][k]) for k in ['P','H','serial','ideal']}
 mean_pairs={}
 for left,right in itertools.combinations(mean_matrices,2):mean_pairs[right+'_minus_'+left]={k:diff(mean_matrices[right][k]-mean_matrices[left][k]) for k in ['P','H','serial','ideal']}
 results[scope]=dict(configs=configs,paired_differences_query_medians=pairs,paired_differences_query_means=mean_pairs,optimistic8_saving_vs6custom_serial={key:diff(matrices['6custom']['serial']-matrices[key]['ideal']) for key in ['8custom','8cuvs']})
out=dict(scope='Fixed uniform64 validation descriptive four-path prefix comparison, not measured E2E or full-cuVS quality qualification. All3passes retained with actual candidate-specific raw cost; no outlier deletion.',queries=64,observations_per_configuration=192,policies=policy,bindings=dict(producer_summary_sha256=sha(P),manifest_sha256=sha(M),actual_results_sha256=binding,raw_audit_sha256={str(p):sha(p) for p in auditpaths}),definitions=dict(P='Ordinary candidate-ready producer timing; host wall and CUDA event interval reported separately',H='Actual-set cold full4096 HBF model service',L='Actual-set bank/channel resource lower bound, never FIFO H',serial='P_repeat+H_repeat, then perquery median over all3passes',ideal='max(P_repeat,L_repeat) fixed-producer optimistic bound, then perquery median; ignores release dependencies',ci='Normal95 interval over paired differences of64query aggregates; medians and three-pass means separately. Never192independent units',tails='Empirical sample p95/p99 of64query medians; no population-tail guarantee',excluded='Coarse routing, external frontend, actual raw-fetch transport implementation, raw scoring/top10, queueing, startup',cuda_interval='Event interval includes CPU prepare/dispatch gaps; not pure kernel sum'),results=results,source_sha256=sha(__file__))
D=ROOT/'resident8/ordinary_paired_fourpath64';D.mkdir(exist_ok=True);(D/'all_passes.json').write_text(json.dumps(detail,indent=2));(D/'per_query_medians.json').write_text(json.dumps(perquery,indent=2));(D/'summary.json').write_text(json.dumps(out,indent=2));print('COMPLETE')

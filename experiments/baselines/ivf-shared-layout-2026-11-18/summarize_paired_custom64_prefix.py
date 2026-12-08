"""One lightweight remote paired analysis, frozen uniform64 only, no GPU imports."""
import socket,os
os.environ['OPENBLAS_NUM_THREADS']='1'
assert socket.gethostname()=='kexin-server'
from pathlib import Path
import json,hashlib,numpy as np
ROOT=Path('/home/kexin/ivf-shared-layout-2026-11-18');M=ROOT/'resident8/ordinary_entrypoint_performance_membership.json';P=ROOT/'ordinary_custom64_summary.json';A=ROOT/'resident8/ordinary_uniform64_audit_custom6_custom8/per_query.json'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
manifest=json.loads(M.read_text());qids=manifest['uniform_query_ids'];assert len(qids)==len(set(qids))==64 and not set(qids)&set(manifest['stress_query_ids']);producer=json.loads(P.read_text());audit=json.loads(A.read_text());perquery={};inputs={}
for bits in [6,8]:
 key=f'ordinary_serving_sample64_{bits}_custom_v1';path=ROOT/f'resident{bits}'/key/'results.json';actual=json.loads(path.read_text());assert actual['complete'];assert producer['configs'][str(bits)]['result_sha256']==sha(path)==audit[key]['result_sha256'];assert actual['config']['qids']==qids and actual['config']['phase']=='sample64';assert producer['configs'][str(bits)]['manifest_sha256']==sha(M);assert set(producer['configs'][str(bits)]['query_medians'])==set(map(str,qids));inputs[str(bits)]=sha(path)
 for qi in qids:
  measurements=[r for r in actual['rows'] if r['qid']==qi];cost=[r for r in audit[key]['rows'] if r['qid']==qi];assert len(measurements)==len(cost)==3;assert {r['repeat'] for r in measurements}=={0,1,2};assert len({r['positions_sha256'] for r in cost})==1
  for m in measurements:assert m['positions_i32_sha256']==cost[0]['positions_sha256']
  assert len({r['hbf_service_us'] for r in cost})==len({r['resource_lb_us'] for r in cost})==1
  entry=perquery.setdefault(str(qi),{'qid':qi});entry[f'H{bits}_us']=cost[0]['hbf_service_us'];entry[f'L{bits}_us']=cost[0]['resource_lb_us']
  for name in ['wall_ms','cuda_interval_ms']:
   value=float(np.median([r[name] for r in measurements]));assert value==producer['configs'][str(bits)]['query_medians'][str(qi)][name];entry[f'P{bits}_{name[:-3]}_us']=1000*value

def describe(values):
 a=np.asarray(values);return dict(mean_us=float(a.mean()),sample_p95_us=float(np.quantile(a,.95)),sample_p99_us=float(np.quantile(a,.99)))
def paired(values):
 a=np.asarray(values);mean=float(a.mean());margin=float(1.96*a.std(ddof=1)/np.sqrt(len(a)));return dict(mean_us=mean,paired_normal95_ci_us=[mean-margin,mean+margin],sample_p95_us=float(np.quantile(a,.95)))
scopes={}
for scope in ['wall','cuda_interval']:
 arrays={};metrics={}
 for bits in [6,8]:
  p=np.array([perquery[str(q)][f'P{bits}_{scope}_us'] for q in qids]);h=np.array([perquery[str(q)][f'H{bits}_us'] for q in qids]);lb=np.array([perquery[str(q)][f'L{bits}_us'] for q in qids]);assert np.all(h+1e-8>=lb);arrays[bits]={'P':p,'H':h,'L':lb,'serial':p+h,'ideal':np.maximum(p,lb)};metrics[str(bits)]={k:describe(v) for k,v in arrays[bits].items()}
 scopes[scope]=dict(configs=metrics,paired_8_minus_6={k:paired(arrays[8][k]-arrays[6][k]) for k in ['P','H','serial','ideal']},optimistic8_saving_vs6_serial=paired(arrays[6]['serial']-arrays[8]['ideal']))
out=dict(scope='Frozen uniform64 descriptive paired prefix analysis; stress excluded; three timing repetitions reduced to perquery median. Not measured E2E or actual overlap.',queries=64,input_bindings=dict(manifest_sha256=sha(M),producer_summary_sha256=sha(P),raw_hbf_perquery_audit_sha256=sha(A),actual_result_sha256=inputs),definitions=dict(P='Measured ordinary candidate-ready producer perquery median, ms converted to us',H='Same actual candidate set cold full4096 HBF model service, tR2.72',L='Same actual candidate set bank/channel resource lower bound; FIFO H is NOT substituted',serial='P+H conditional no-overlap prefix composition',ideal='max(P,L) optimistic fixed-producer resource lower bound, ignoring candidate release/dependency restrictions',paired_8_minus_6='Positive means8B larger/slower for this prefix metric',wall='Host wall time includes ordinary dispatch and synchronization to GPU-selected-position-ready',cuda_interval='CUDA event interval includes host preparation/dispatch gaps; not pure kernel sum',excluded='Unmeasured coarse routing, external frontend, actual raw fetch/transport implementation, raw GPU scoring/top10, queueing and startup',statistics='Normal95 CI for paired query mean; p95/p99 are empirical quantiles of only64 query medians, not population-tail guarantees'),results=scopes,source_sha256=sha(__file__))
D=ROOT/'resident8/ordinary_paired_custom64';D.mkdir(exist_ok=True);(D/'per_query.json').write_text(json.dumps(list(perquery.values()),indent=2));(D/'summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out['results'],indent=2))

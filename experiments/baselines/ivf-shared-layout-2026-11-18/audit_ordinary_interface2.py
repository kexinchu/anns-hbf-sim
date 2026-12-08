"""Independent CPU-only terminal parity and persistent-capacity description."""
import os,socket
os.environ['OPENBLAS_NUM_THREADS']='1'
assert socket.gethostname()=='kexin-server'
from pathlib import Path
import json,hashlib,numpy as np,argparse
parser=argparse.ArgumentParser();parser.add_argument('--tag',required=True);parser.add_argument('--cuvs8-directory');args=parser.parse_args()
ROOT=Path('/home/kexin/ivf-shared-layout-2026-11-18');M=ROOT/'resident8/ordinary_entrypoint_performance_membership.json'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(M)=='3e23745508090c364f3852081120fea51738619e088c5fde8b5425c985bb1020';membership=json.loads(M.read_text());routes=np.load(ROOT/'resident6/validation2000_routes.npz');hdir=ROOT/'resident8/native_validation_custom_v1/hbf_descriptive';hsummary=json.loads((hdir/'summary.json').read_text());assert hsummary['complete'];assert hsummary['per_query_sha256']==sha(hdir/'per_query.jsonl');hrows={r['qid']:r for r in map(json.loads,(hdir/'per_query.jsonl').read_text().splitlines())};assert set(hrows)==set(range(2000));out={};capacity={}
for bits in [6,8]:
 for method in ['custom','cuvs']:
  D=ROOT/f'resident{bits}'/f'ordinary_serving_interface{bits}_{method}_v1'
  if bits==8 and method=='cuvs' and args.cuvs8_directory:D=Path(args.cuvs8_directory)
  if not (D/'results.json').exists():continue
  result=json.loads((D/'results.json').read_text());assert result['complete'] and result['actual_corpus_gpu_bytes']==bits*1000000000;config=result['config'];assert config['bits']==bits and config['method']==method and config['phase']=='interface';assert config['manifest_sha256']==sha(M);assert config['frozen_routes_sha256']==sha(ROOT/'resident6/validation2000_routes.npz');assert sorted(config['qids'])==[111,1793];assert len(result['rows'])==6
  mem=result['terminal_memory'];assert mem['full_capacity']==result['startup_memory']['full_capacity'] and mem['tile']==result['startup_memory']['tile'];checked=[]
  for row in result['rows']:
   qi=row['qid'];repeat=row['repeat'];assert qi in [111,1793] and repeat in [0,1,2];z=np.load(D/f'q{qi}_pass{repeat}.npz');assert int(z['query_id'])==qi;assert np.array_equal(z['cells'],routes['probes'][qi]);assert int(z['ends'][-1])==int(routes['sizes'][qi]);pos=z['positions'];assert pos.dtype==np.dtype('i4') and np.all(np.diff(pos)>0);assert hashlib.sha256(pos.tobytes()).hexdigest()==row['positions_i32_sha256'];assert row['candidate_set_equal'];assert row['kind']==('full' if row['n']<=mem['full_capacity'] else 'tiled')
   ref=Path(membership['references'][str(qi)]['npz_path']) if bits==8 else ROOT/'resident6/adaptive_native_qualified6_v2'/f'q{qi}_r50000.npz';rz=np.load(ref);assert np.array_equal(z['cells'],rz['cells']) and np.array_equal(z['ends'],rz['ends']);assert np.array_equal(np.sort(pos),np.sort(rz['positions']));assert len(pos)==(20000 if bits==8 else 50000);checked.append([qi,repeat])
  assert set(map(tuple,checked))=={(qi,repeat) for qi in [111,1793] for repeat in [0,1,2]}
  key=f'{bits}b_{method}';out[key]=dict(complete=True,result_sha256=sha(D/'results.json'),actual_npz_all_repeats_match_audited_reference=True,queries=[111,1793],repeats=3,startup_memory=result['startup_memory'],terminal_memory=mem,source_hashes=config['source_hashes'])
  if bits==8:
   qids=np.flatnonzero(routes['sizes']>mem['full_capacity']).astype('i8');service=sum(hrows[int(q)]['service_us'] for q in qids);work=int(routes['sizes'][qids].sum());pages=sum(hrows[int(q)]['pages'] for q in qids);capacity[method]=dict(actual_persistent_full_capacity=mem['full_capacity'],actual_persistent_tile_capacity=mem['tile'],capacity_tiled_queries=len(qids),query_fraction=len(qids)/2000,routed_candidate_work_fraction=work/int(routes['sizes'].sum()),raw_page_fraction=pages/sum(r['pages'] for r in hrows.values()),sum_reference_raw_service_us=service,share_reference_raw_service=service/sum(r['service_us'] for r in hrows.values()),conditional_mean_saving_cap_us=service/2000,classified_query_ids=qids.tolist(),scope='Geometric classification of all2000 fixed route sizes under this actual persistent arena; rawcost uses existing audited CUSTOM candidate reference. Only2query normal-serving parity established here. Conditional elimination cap assumes unchanged candidates/rawservice; not population cuVS qualification, general pipeline/layout/queueing bound or E2E timing.')
report=dict(batch_complete=len(out)==4,available_configurations=len(out),interface_parity=out,new_arena_capacity_classification=capacity,manifest_sha256=sha(M),routes_sha256=sha(ROOT/'resident6/validation2000_routes.npz'),reference_hbf_summary_sha256=sha(hdir/'summary.json'),audit_source_sha256=sha(__file__),scope='CPU-only independent terminal audit, no new GPU context, no parameter search');(ROOT/f'resident8/ordinary_interface2_independent_audit_{args.tag}.json').write_text(json.dumps(report,indent=2));compact=json.loads(json.dumps(report))
for c in compact['new_arena_capacity_classification'].values():del c['classified_query_ids']
(ROOT/f'resident8/ordinary_interface2_independent_audit_{args.tag}_compact.json').write_text(json.dumps(compact,indent=2));print(json.dumps(compact,indent=2))

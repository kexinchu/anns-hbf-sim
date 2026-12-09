"""Root's reviewed 4B/6B family confirmation freeze. Remote execution only."""
import socket
assert socket.gethostname() == 'kexin-server'
import hashlib,json
from pathlib import Path
import numpy as np
import native_confirm_full6 as runner

root=Path(__file__).resolve().parent
r=root/'resident6'
target=r/'full6_quality_cost_frozen.json'
assert not target.exists(), 'Never overwrite a prior confirmation freeze'
hashes=runner.source_contract(root)
assert hashes['source_sha256']=='b5c6f9d83db3af10da2a6927b257e526a9b4c600326ce3726d533dde3108eea0'
checked=json.loads((r/('native_confirmation_validation_'+hashes['source_sha256'][:12])/'results.json').read_text())
assert checked.get('complete') is True
assert checked['config']['source_hashes']==hashes
assert {(q['model'],q['qid']) for q in checked['rows']}=={(m,q) for m in ['pq8x4','pq8x6'] for q in [111,354]}
for row in checked['rows']:
    for value in row['widths'].values():
        assert value['warm_graph_scores_and_positions_equal'] is True
        assert value['actual_R']==min(value['requested_R'],row['routed_vectors'])
current=runner.file_provenance(root)
runner.check_file_provenance(checked['config']['file_provenance'],current)
quality=json.loads((r/'full6_validation_root_audit.json').read_text())
weak=json.loads((r/'full6_weak_quality_root_summary.json').read_text())
assert quality['queries']==2000
assert quality['methods']['pq8x6_r50000']['strict_id']['joint_gate']
assert weak['200000']['joint_gate']
cost=json.loads((r/'gpu_full_qualified16_summary.json').read_text())
assert all(cost[str(b)]['queries']==16 and cost[str(b)]['min_overlap']==1.0 for b in [4,6])
order=np.random.default_rng(20261118).permutation(np.arange(2000,10000))
ids=order[128:1152].astype('<i8')
assert len(ids)==1024 and not np.isin(ids,order[:128]).any()
gate=dict(authorized=True,**hashes,query_ids=ids.tolist(),query_ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
          route_order='numpy_argpartition_original_317',candidate_tie_rule='gpu_float32_score_then_global_input_position',
          raw_tie_rule='integer_squared_L2_then_original_ID',layout_sha256=checked['config']['layout_sha256'],
          book_content_sha256=checked['config']['book_content_sha256'],file_provenance=current)
evidence={name:hashlib.sha256((r/name).read_bytes()).hexdigest() for name in ['full6_validation_root_audit.json','full6_weak_quality_root_summary.json','gpu_full_qualified16_summary.json','qualified16_root_prefix_audit.json']}
freeze=dict(widths={'pq8x4':[200000],'pq8x6':[50000]},cascade=[],native_confirmation=gate,
            primary_quality={'metric':'strict_original_ID_Recall@10','mean_min':.95,'fraction_recall_ge_point9_min':.9,'confidence_intervals':'report uncertainty; do not change declared point gate'},
            selection='Only tested4B/6B widths passing both complete2000validation point gates; nativefixed16 cost measured before confirmation. No global-best claim.',
            scope='Actual GPUcandidate quality with CPUinteger rawrerank; boundedselector is not V6timingimplementation. No GPUrawruntime/E2E claim. OriginalIMIpacking, pending stronger8Bfullvalidation.',
            prior_exposure='Public benchmark queries had historical benchmark exposure; current confirmation excludes2000validation and first128 inspected queries, and is not used for current fitting/selection.',
            evidence_sha256=evidence)
with target.open('x') as f:json.dump(freeze,f,indent=2)
print(json.dumps({'path':str(target),'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'query_count':1024,'query_ids_sha256':gate['query_ids_sha256'],'scope':freeze['scope']}))

"""Final artifact consistency checks; does not rerun search or GPU work."""
import json,hashlib,math
from trace_io import P
load=lambda p:json.loads((P/p).read_text())
complete=load('runs/COMPLETE.json');assert complete['pass_']
manifest=load('runs/manifest.json');mh=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest();assert mh==complete['manifest_sha256']
for name,h in manifest['hashes'].items():assert hashlib.sha256((P/name).read_bytes()).hexdigest()==h,name
passes=list((P/'runs').glob('*/PASS.json'));assert len(passes)==complete['calibration_cases']+complete['test_cases']
for f in passes:
 r=json.loads(f.read_text());assert r['pass_'] and r['ledger_verified'] and r['manifest_sha256']==mh
 rr=[json.loads(s) for s in (f.parent/'result.jsonl').read_text().splitlines()];assert len(rr)==9 and rr[-1]['summary']
 assert rr[-1]['peak_frames']<=32 and rr[-1]['peak_read_credits']<=32 and rr[-1]['reserved_HBM_bytes']<=8*2**30
 assert all(q['cache_bytes']<=256*2**20 for q in rr[:-1])
assert load('events_small/validation.json')['pass_'];assert load('data/validation.json')['traces']==256
assert load('gpu/correctness.json')['pass_'];g=load('gpu/validation.json');assert all(x['accepted'] for x in g['groups'].values()) and g['pipeline_accepted']
assert hashlib.sha256((P/'kernels.cu').read_bytes()).hexdigest()==g['source_sha256']
c=load('gpu/control_pipeline.json');assert c['control_gate']['accepted'] and c['pipeline_gate']['accepted']
assert all(not json.loads(l)['foreign'] for l in (P/'gpu/guard.jsonl').read_text().splitlines())
result=load('analysis/results.json');assert result['conditional_simulation'] and not result['hardware_search_accepted'];assert set(result['matched'])=={'A','Ac','B','C'}
lookup={r['name']:r for r in result['endpoints']}
for row in result['endpoints']:
 assert row['rounds']<=row['navigation_epochs']
 if row['mode']=='A':
  other=lookup[row['name'].replace('_A_','_Ac_')]
  for key in ['pages','rounds','navigation_epochs','navigation_admissions','recall_latency_cohort']:assert row[key]==other[key],(row['name'],key)
  assert other['scores']>=row['scores']
assert all('HBF Lat' not in line for line in (P/'REPORT.md').read_text().splitlines() if line.startswith('|'))
for mode,b in result['brackets'].items():
 assert b['lower']['recall']<=.955<=b['upper']['recall'] and 0<=b['upper_weight']<=1
 assert math.isfinite(result['matched'][mode]['mean_response_us']) and result['matched'][mode]['mean_response_us']>0
assert all(q['scored'] is None for q in load('data/quality.json') if q['mode']=='Ac')
files=['REPORT.md','REPORT_METHODS.md','ERRATA.md','analyze.py','write_report.py','final_checks.py','data/quality.json','analysis/results.json','analysis/endpoints.csv','provenance.json']
checks=dict(pass_=True,completed_cases=len(passes),calibration_cases=complete['calibration_cases'],test_cases=complete['test_cases'],stage_calibration_accepted=True,physical_HBF_calibrated=False,native_GPU_search_calibrated=False,all_gpu_guard_checks_clear=True,manifest_sha256=mh,final_hashes={f:hashlib.sha256((P/f).read_bytes()).hexdigest() for f in files})
(P/'CHECKS.json').write_text(json.dumps(checks,indent=2));(P/'STATUS.md').write_text(f"已完成 {len(passes)} 个用例（{complete['calibration_cases']} 校准、{complete['test_cases']} 留出端点），逐页账本和最终工件核对通过。GPU 阶段校准通过；物理 HBF 与原生 GPU 完整搜索未校准。结果是固定 8 查询突发、4096 查询质量曲线插值的条件模拟。详见 REPORT.md。\n");print(json.dumps(checks,indent=2))

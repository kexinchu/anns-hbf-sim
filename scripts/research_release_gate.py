"""Reproducible research-scenario release gate. Never grants hardware acceptance."""
import pathlib,json,tarfile,math,hashlib,sys
root=pathlib.Path(__file__).resolve().parents[1];bundle=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2]);freeze=json.loads((root/'calibration/research-v1/freeze-r2.json').read_text())
for f,h in freeze.items():assert hashlib.sha256((root/f).read_bytes()).hexdigest()==h,'frozen source changed: '+f
with tarfile.open(bundle) as archive:
 def read(name):return archive.extractfile(name).read().decode()
 def obj(name):return json.loads(read(name))
 base='research-v1-acceptance-r2';v=obj(base+'/verdict.json');assert v['trace_count']==320 and v['scenario_count']==60 and v['single_CTA_C4_regression'] and v['unique_cost_accounting']
 assert not v['hardware_accepted'] and not v['HBM_HBF_performance_conclusions'] and v['physical_outstanding_sector_capacity'] is None
 reference=json.loads((root/'gpu/evidence/resident-c4-20261203/resident-c4-acceptance/records.json').read_text());reference={(r['beam'],r['query']):r for r in reference}
 records=obj(base+'/records.json');assert len({(r['beam'],r['query']) for r in records})==320
 for r in records:
  ref=reference[r['beam'],r['query']];assert math.isclose(r['predicted_ns'],ref['predicted_ns'],rel_tol=1e-9)
  assert math.isclose(sum(r['charges'].values()),r['predicted_ns'],rel_tol=1e-9)
 scenario_count=0
 for member in archive.getmembers():
  if member.name.startswith(base+'/beam') and member.name.endswith('.json'):
   s=obj(member.name);keys=[(e['cta'],e['stage']) for e in s['events']];assert len(keys)==len(set(keys));assert s['physical_outstanding_sector_capacity'] is None
   for e in s['events']:
    assert e['kind'] in ['compute','payload_inclusive','launch_residual'] and e['end_ns']>=e['start_ns']
    if e['kind']=='launch_residual':assert e['sm'] is None
   assert math.isclose(sum(e['service_ns'] for e in s['events']),sum(s['service_work_ns'].values()),rel_tol=1e-9)
   scenario_count+=1
 assert scenario_count==60
 assert obj('research-v1-reload/audit.json')['independent_checksum_oracle'] and obj('research-v1-reload/audit.json')['cases']==72
 assert read('research-v1-reload-negative.exit').strip()=='1' and 'first reload checksum' in read('research-v1-reload-negative.log')
 assert read('research-v1-reload-memcheck.exit').strip()=='0' and 'ERROR SUMMARY: 0 errors' in read('research-v1-reload-memcheck.log')
 assert '100% tests passed, 0 tests failed out of 11' in read('research-v1-tests.log')
result=dict(research_scenario_acceptance=True,scope='frozen per-query resident ANNS cost replay with explicit sharing scenarios',trace_count=320,scenario_count=60,first_reload_cases=72,physical_outstanding_sector_capacity=None,hardware_accepted=False,HBM_HBF_performance_conclusions=False,not_supported=['calibrated multiCTA timing','crossCTA cache interference prediction','absolute HBM/HBF performance'],source_freeze_sha256=hashlib.sha256((root/'calibration/research-v1/freeze-r2.json').read_bytes()).hexdigest(),bundle_sha256=hashlib.sha256(bundle.read_bytes()).hexdigest())
out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

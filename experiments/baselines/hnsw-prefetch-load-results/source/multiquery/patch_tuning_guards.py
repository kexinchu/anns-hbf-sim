from pathlib import Path
p=Path(__file__).resolve().parent/'tuning_driver.py';s=p.read_text()
a=" if (OUT/'runs_index.json').exists():RUNS.update(json.loads((OUT/'runs_index.json').read_text()))"
b=" if (OUT/'plan.json').exists():assert json.loads((OUT/'plan.json').read_text())['_sha256']==PLAN['_sha256'],'refuse mixing results from different plans'\n if (OUT/'source_manifest.json').exists():\n  previous=json.loads((OUT/'source_manifest.json').read_text())\n  assert previous['engine_sha256']==sha(R/'concurrent_analysis/shared_simulator.py') and previous['adapter_sha256']==sha(D/'shared_adapter.py'),'refuse reusing results after source change'\n if (OUT/'runs_index.json').exists():RUNS.update(json.loads((OUT/'runs_index.json').read_text()))"
assert a in s;s=s.replace(a,b)
a=" save(OUT/'frozen_selection.json',{'plan':PLAN"
b=" original=json.loads((OUT/'source_manifest.json').read_text())\n assert original['engine_sha256']==sha(R/'concurrent_analysis/shared_simulator.py') and original['adapter_sha256']==sha(D/'shared_adapter.py'),'source drift during tuning'\n assert PLAN['gpu_profile_sha256']==sha(PLAN['gpu_profile_path']),'GPU profile drift during tuning'\n save(OUT/'frozen_selection.json',{'plan':PLAN"
assert a in s;s=s.replace(a,b);p.write_text(s)

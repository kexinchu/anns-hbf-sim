from pathlib import Path
import time
r=Path(__file__).resolve().parent
p=r/'candidate_prequeue_validation.py';s=p.read_text().replace("candidate_twophase_provisional_profile.json","candidate_measured_provisional_profile.json").replace("candidate_twophase_finalists.json","candidate_measured_finalists.json")
p.write_text(s)
for i in range(120):
 if (r/'candidate_measured_finalists.json').exists():break
 time.sleep(2)
else:raise RuntimeError('measured finalists missing')
import runpy
runpy.run_path(str(p),run_name='__main__')

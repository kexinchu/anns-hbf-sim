from pathlib import Path
import subprocess,concurrent.futures
p=Path(__file__).resolve().parent
assert (p/'CHECKED').exists()
def resource(args):
 B,r,rule=args
 with (p/f'resources-b{B}-r{r}-p{rule}.log').open('w') as f:subprocess.run(['python3','resource_audit.py',str(B),str(r),str(rule)],cwd=p,stdout=f,stderr=subprocess.STDOUT,check=True)
 print('RESOURCE_PASS',B,r,rule,flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:list(ex.map(resource,[(B,r,rule) for B in (1,8) for r in (0,1) for rule in (0,1)]))
for script in ['analyze.py','make_report.py','make_conclusions.py','collect_provenance.py','final_acceptance.py']:subprocess.run(['python3',script],cwd=p,check=True)
print('POSTCHECK COMPLETE',flush=True)

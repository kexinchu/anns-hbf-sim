"""A full output filesystem must fail; truncated artifacts cannot look successful."""
import subprocess,json
from trace_io import P
out=P/'io_checks';rows=[]
for bad in ['result','ledger']:
 result='/dev/full' if bad=='result' else str(out/'io_negative_result.jsonl');ledger='/dev/full' if bad=='ledger' else str(out/'io_negative_ledger.jsonl')
 args=[str(P/'replay'),str(P/'small/A.list'),str(P/'small/A.inv'),result,ledger,'2','4','1',str(P/'small/costs.txt'),'2720000','1','4']
 r=subprocess.run(args,capture_output=True,text=True,timeout=60);assert r.returncode!=0 and 'FAIL' in r.stderr,(bad,r.returncode,r.stderr);rows.append(dict(fault=bad,exit=r.returncode,stderr=r.stderr))
(out/'validation.json').write_text(json.dumps(dict(pass_=True,full_filesystem_rejected=True,rows=rows),indent=2));print('PASS both full-filesystem failures rejected')

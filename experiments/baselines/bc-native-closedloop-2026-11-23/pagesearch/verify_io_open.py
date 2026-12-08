#!/usr/bin/env python3
"""Trace one native profile invocation's actual graph-open flags."""
import json,os,subprocess,sys
from pathlib import Path
root=Path('/home/kec23008/bc-native-closedloop-20261123')
source=root/'results/pagesearch-preflight-octopus-nav10'
out=root/'results/pagesearch-openat-diagnostic'
case=json.loads((source/'case.json').read_text());run=json.loads((source/'run.json').read_text())
cmd=run['command'];cmd[cmd.index('--result_path')+1]=str(out/'native')
env=os.environ.copy();env.update({k:v for k,v in case['environment'].items() if v is not None})
env.update(BC_STATS_PREFIX=str(out/'native'),BC_PROFILE_IO_PREFIX=str(out/'timeline'),
           OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='8')
env.pop('BC_WARMUP_FILE',None)
tracecmd=['strace','-f','-e','trace=openat','-o',str(out/'openat.log'),*cmd]
if '--existing' not in sys.argv:
    subprocess.run([sys.executable,str(root/'monitor_native.py'),'--output',str(out),
     '--lock',str(root/'measurement.lock'),'--budget-mib','256','--',*tracecmd],env=env,check=True)
matches=[line for line in (out/'openat.log').read_text().splitlines() if 'sift1m_disk.index' in line]
direct=[line for line in matches if 'O_DIRECT' in line]
assert len(direct)==1 and all('= -1' not in line for line in matches),matches
assert json.loads((out/'run.json').read_text())['exit_code']==0
doc={'complete':True,'graph_opens':matches,'direct_graph_open':direct[0],
 'scope':'Native graph metadata has a normal read open; actual page-search reader opens O_DIRECT, with successful checked 4KiB asynchronous completions. strace timings excluded from performance and resource conclusions.',
 'audit_correction':'Initial parser incorrectly expected only one graph open and rejected the valid metadata plus O_DIRECT sequence; retained raw trace reused without rerunning search.'}
(out/'IO_VALIDATION.json').write_text(json.dumps(doc,indent=2)+'\n')
print(json.dumps(doc,indent=2))

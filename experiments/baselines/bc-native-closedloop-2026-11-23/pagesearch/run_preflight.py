#!/usr/bin/env python3
"""Frozen three-case NVMe deployment diagnostics, not formal tuning."""
import json,subprocess,sys
from pathlib import Path
root=Path('/home/kec23008/bc-native-closedloop-20261123')
assert json.loads((root/'pagesearch/DEPLOYMENT.json').read_text())['complete']
for method,nav,budget in [('octopus',10,256),('starling',10,256),('octopus',25,512)]:
    output=root/'results'/f'pagesearch-preflight-{method}-nav{nav}'
    cmd=[sys.executable,str(root/'pagesearch/run_case.py'),'--output',str(output),
      '--split','profile','--kind','instrumented','--method',method,'--threads','8',
      '--cpus','32-39','--L','100','--width','16','--budget-mib',str(budget),
      '--nav-percent',str(nav),'--mem-L','16','--cache-nodes','0',
      '--cache-train','common','--use-ratio','1','--target-recall','.99']
    subprocess.run(cmd,check=True)

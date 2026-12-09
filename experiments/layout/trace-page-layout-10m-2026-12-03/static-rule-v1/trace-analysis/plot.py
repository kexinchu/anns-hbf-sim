import os,json,ast
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/trace-layout-mpl')
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent;fn=next(n for n in ast.parse((D/'run.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='parse');ns={};exec(compile(ast.Module(body=[fn],type_ignores=[]),'p','exec'),ns);parse=ns['parse']
fig,axes=plt.subplots(4,2,figsize=(12,12))
for row,qi in enumerate([1879,1074,905,3263]):
 specs=[('local','Local','#1f77b4'),('rule','R0-16','#d62728')]
 if qi==1879:specs.append(('local_skip3121958','Local: defer 3121958','#2ca02c'))
 if qi==1074:specs.append(('skip9554697','R0: defer 9554697','#2ca02c'))
 if qi==905:specs.append(('local_skip5351188','Local: defer 5351188','#2ca02c'))
 if qi==3263:specs.append(('skip6502734','R0: defer 6502734','#2ca02c'))
 for tag,label,color in specs:
  tr=parse(D/f'q{qi}_{tag}.trace');steps=sorted(set(tr['waves'])|set(tr['parents']));axes[row,0].plot(steps,[len(tr['parents'].get(k,[])) for k in steps],marker='.',label=label,color=color);axes[row,1].plot(steps,[sum(len(v) for t,v in tr['waves'].items() if t<=k) for k in steps],marker='.',label=label,color=color)
 for col in range(2):axes[row,col].set_title(f'Query {qi}');axes[row,col].set_xlabel('Expansion step (0: initial reads)');axes[row,col].grid(alpha=.2);axes[row,col].legend(fontsize=7)
 axes[row,0].set_ylabel('Nodes expanded');axes[row,1].set_ylabel('Cumulative logical pages')
fig.suptitle('Fixed L96 / width16: observed paths and single-node extra-score suppression')
fig.tight_layout();fig.savefig(D/'trajectory.png',dpi=150);fig.savefig(D/'trajectory.pdf')

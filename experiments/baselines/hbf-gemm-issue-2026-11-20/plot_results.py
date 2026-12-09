import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path('/home/kec23008/hbf-gemm-issue-2026-11-20');d=json.loads((p/'deployment_summary.json').read_text())
fig,axs=plt.subplots(1,2,figsize=(12,4.3),constrained_layout=True)
names=['Previous accepted','GEMM cache optimization'];colors=['#3a9474','#739aba','#a899bf']
for i,r in enumerate(d):
 vals=[r['stages_ms']['gemm'],r['stages_ms']['local_top10'],r['wall_ms']-r['stages_ms']['gemm']-r['stages_ms']['local_top10']];left=0
 for v,label,c in zip(vals,['GEMM','Exact local top10','Other endpoint cost'],colors):axs[0].barh(i,v,left=left,color=c,label=label if i==0 else None);left+=v
 axs[0].text(left+.3,i,f"{left:.2f} ms",va='center')
axs[0].set_yticks([0,1],names);axs[0].invert_yaxis();axs[0].set_xlim(0,60);axs[0].set_xlabel('CPU query to CPU top10 latency (ms)');axs[0].legend(loc='lower right',fontsize=8);axs[0].set_title('B=2048, A6000: 20 paired repetitions')
labels=['Nominal FP32 peak','At NCU 1.41 GHz','After issue + mix','After tile waste'];vals=[38.7,30.32064,617.398272/39.145760,475.6814888/39.145760]
axs[1].barh(range(4),vals,color=['#aab5c2','#93adbb','#679da6','#3a9474']);axs[1].set_yticks(range(4),labels);axs[1].invert_yaxis();axs[1].set_xlim(0,45);axs[1].set_xlabel('TFLOP/s');axs[1].set_title('Baseline GEMM diagnostic (NCU replay)')
for i,v in enumerate(vals):axs[1].text(v+.5,i,f'{v:.2f}',va='center')
fig.savefig(p/'results.png',dpi=180)

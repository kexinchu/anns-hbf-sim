from pathlib import Path
import sqlite3,json,os
P=Path(__file__).resolve().parent/'specialized';os.environ['MPLCONFIGDIR']=str(P/'mplcache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
c=sqlite3.connect(P/'scorepaths_timeline.sqlite')
rows=[]
for start,end,name in c.execute("select start,end,text from NVTX_EVENTS where text like 'Ac_0_%' or text like 'B_0_%' order by start"):
 ks=list(c.execute('select start,end,registersPerThread,staticSharedMemory from CUPTI_ACTIVITY_KIND_KERNEL where start>=? and end<=?',(start,end)))
 assert len(ks)==1,(name,ks)
 a,b,regs,shared=ks[0];rows.append(dict(name=name,start_ns=a,end_ns=b,kernel_us=(b-a)/1000,nvtx_us=(end-start)/1000,registers=regs,shared_bytes=shared))
assert len(rows)==10
(P/'timeline_audit.json').write_text(json.dumps(rows,indent=2))
fig,ax=plt.subplots(figsize=(9,6),layout='constrained')
for i,r in enumerate(rows):
 color={'ffma':'#2878b5','mma':'#e88524','split2':'#29996b','split4':'#9467bd','candidate2':'#c44e52'}[r['name'].split('_')[-1]]
 ax.barh(i,r['kernel_us'],color=color,height=.65);ax.text(r['kernel_us']+12,i,f'{r["kernel_us"]:.1f} us',va='center',fontsize=9)
ax.set_yticks(range(10),[r['name'] for r in rows]);ax.invert_yaxis();ax.set_xlabel('CUPTI kernel duration (us); starts aligned for comparison');ax.set_xlim(0,max(r['kernel_us'] for r in rows)*1.18);ax.spines[['top','right']].set_visible(False)
ax.set_title('Original Nsight Systems GPU events, separate profiling run')
for ext in ['png','svg']:fig.savefig(P/('timeline.'+ext),dpi=160)
print(rows)

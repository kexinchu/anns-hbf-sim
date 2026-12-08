from pathlib import Path
import json,statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
arms=[json.loads((R/name).read_text()) for name in ['fast-results.json','slow-results.json']]
series=[[z for z in arm if z['bits']==bits] for arm in arms for bits in (4,7)]
for a in series:
 assert len(a)==5 and min(z['recall'] for z in a)>=.99
 print('QPS',st.median(z['qps'] for z in a),'recall min',min(z['recall'] for z in a),'reads',st.median(z['reads'] for z in a))
fig,axes=plt.subplots(1,2,figsize=(7,3.3),layout='constrained')
for j,ax in enumerate(axes):
 for i in range(2):
  ys=[z['qps'] for z in series[2*j+i]]
  ax.bar(i,st.median(ys),color=['#177b78','#b66431'][i],width=.57)
  ax.scatter([i+(r-2)*.035 for r in range(5)],ys,color='black',s=9)
 ax.set_xticks([0,1],['4-bit / R32','7-bit / R16']);ax.set_ylabel('Queries / second');ax.set_title(['Host DRAM','NVMe, 5k pages/s cap'][j])
fig.suptitle('LAION-2M · Recall@10 ≥ 0.99 · median and five runs');fig.savefig(R/'crossover.png',dpi=170)
v=Path('/Users/kexin.chu/.codex/visualizations/2026/11/12/01a1d1e3-a138-70d3-94be-daa688750356/anns-crossover.html')
s=v.read_text()
if 'DATA_HERE' in s:v.write_text(s.replace('DATA_HERE',json.dumps([[{k:z[k] for k in ['qps','wall_s']} for z in a] for a in series])))

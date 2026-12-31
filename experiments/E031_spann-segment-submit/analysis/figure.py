"""Publication-size tradeoff on the confirmation trace. Times in microseconds per batch."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
def read(name):
    with (ROOT/'analysis'/name).open() as f:
        return list(csv.DictReader(f))
gpu={int(r['grain']):r for r in read('cuda_pairs.csv') if r['round']=='confirm' and r['rep']=='both'}
sim={int(r['grain']):r for r in read('model_grid.csv') if
     r['round']=='confirm' and r['rep']=='both' and r['scenario']=='early'}
grain=[65536,131072,262144,524288]
labels=['65,536','131,072','262,144','524,288']
fig,(left,right)=plt.subplots(1,2,figsize=(10.5,4.0),layout='constrained')
for field,table,label,style in [('first_earlier_us',gpu,'First GPU commit (4060)', 'o-'),
        ('first_ready_earlier_us',sim,'HBF eligible (model)','s-'),
        ('first_issue_earlier_us',sim,'First HBF issue (model)','^-')]:
    left.plot(range(4),[float(table[g][field]) for g in grain],style,label=label,linewidth=1.6)
left.set_ylabel('Lead vs. whole-batch publication (µs)')
left.set_title('When the first pages become available')
left.legend(frameon=False,fontsize=8)
xs=[float(sim[g]['qps_gain_vs_whole_pct']) for g in grain]
ys=[float(sim[g]['p99_gain_vs_whole_us']) for g in grain]
right.axhline(0,color='#777777',lw=.8);right.axvline(0,color='#777777',lw=.8)
right.scatter(xs,ys,color='#126f71',s=48)
for label,x,y in zip(labels,xs,ys):
    right.annotate(label,(x,y),xytext=(5,5),textcoords='offset points',fontsize=8)
right.margins(.32)
right.set_xlabel('Throughput gain vs. whole (%)')
right.set_ylabel('P99 reduction vs. whole (µs)')
right.set_title('End-to-end gain, immediate visibility')
left.set_xticks(range(4),labels)
left.set_xlabel('Unique 4 KiB pages per publication')
left.axhline(0,color='#777777',lw=.8)
for ax in (left,right):
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.20)
fig.savefig(ROOT/'figures/segment-size.png',dpi=170)

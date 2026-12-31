"""Draw the measured throughput comparison and export the controls and validation."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
for weight in ('Regular','Bold'):
    font_manager.fontManager.addfont(f'/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc')
plt.rcParams['font.family'] = ['Noto Sans CJK JP', 'DejaVu Sans']
plt.rcParams['pdf.fonttype'] = 42
from matplotlib.ticker import FuncFormatter, MultipleLocator
import numpy as np

from bench import S, MODES

OUT=Path(__file__).resolve().parent/'figure'
RD=S/'results'
LABEL={'vram':'全显存 RaBitQ','dram':'GPU + DRAM','nvme':'GPU + NVMe',
       'hbf-fixed':'HBF 固定 Top-R','hbf-feedback':'HBF 按页反馈',
       'hbf-256':'HBF fixed 256','feedback-256':'HBF feedback / 256'}
MAIN=MODES[:5]

def read(name):return json.loads((RD/name).read_text())
def collect(size,key):
    final=read(f'confirm-{size}m-{key}.json')
    b=final['b']
    sample=read(f'{size}m.{key}.{b}.json')
    trials=final['trials']
    return dict(millions=size,system=key,status='qualified',qps=final['rate'],
                mean_ms=np.mean([t['lat_ms'] for t in trials]),max_seed_mean_ms=max(t['lat_ms'] for t in trials),
                measured_completed_qps=np.mean([t['completed_qps'] for t in trials]),
                recall_at_10=sample['recall'],batch=b,nprobe=sample['params'][0],R=sample['params'][1],
                pages_per_query=sample['pages'] if key not in ('vram','vram-exact','dram') else None,
                media_batch_ms=sample['media_ms'] if 'hbf' in key or 'feedback' in key else None,
                peak_observed_gib=max(sample['peak'],final['peak'])/2**30,
                clock='GPU + simulated HBF' if key not in ('vram','vram-exact','dram','nvme') else 'device wall clock')

def run():
    OUT.mkdir(exist_ok=True)
    rows=[collect(n,k) for n in (1,10) for k in MODES]
    cap=read('capacity.json')
    if (RD/'confirm-1m-vram-exact.json').exists():
        rows.append(collect(1,'vram-exact'))
        rows.append(dict(millions=10,system='vram-exact',status='full FP16 vectors exceed 7 GiB'))
    for k in MODES:
        rows.append(dict(millions=100,system=k,status='resident index exceeds 7 GiB'))
    with (OUT/'scale.csv').open('w') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    limits=rows[:len(MODES)*2]
    assert all(r['recall_at_10']>=.95 and r['max_seed_mean_ms']<=10 and r['peak_observed_gib']<=7 for r in limits)
    fig,axes=plt.subplots(1,3,figsize=(12.1,4.35),gridspec_kw={'width_ratios':[1.45,1.45,.98]})
    fig.subplots_adjust(left=.155,right=.985,bottom=.21,top=.73,wspace=.14)
    fig.text(.018,.925,'LAION 向量检索的可持续吞吐量',fontsize=20,weight='bold',ha='left',color='#142d3a')
    fig.text(.019,.847,'单张 RTX 4060 Laptop GPU     /     显存预算 7 GiB     /     Recall@10 ≥ 95%     /     平均响应时间 ≤ 10 ms',fontsize=11,color='#435969')
    colors=['#25495a','#537c86','#9caab0','#cd8a47','#177f78']
    maximum=max(r['qps'] for r in limits)*1.27
    for ax,n in zip(axes[:2],(1,10)):
        ax.set_title(f'{n}M 向量',loc='left',fontsize=13,weight='bold',pad=10)
        for j,(k,color) in enumerate(zip(MAIN,colors)):
            row=next(r for r in rows if r['millions']==n and r['system']==k)
            x=row['qps']
            ax.barh(j,x,color=color,height=.53,zorder=2,
                    hatch='///' if k.startswith('hbf') else None,edgecolor='white',linewidth=.4)
            ax.text(x+maximum*.016,j,f'{x/1000:.1f}k',va='center',fontsize=9,weight='bold',color='#243642')
        ax.set_xlim(0,maximum)
        ax.set_ylim(4.55,-.6)
        ax.set_yticks(range(5),[LABEL[k] for k in MAIN] if n==1 else [])
        ax.tick_params(axis='both',length=0,labelsize=10,pad=5)
        ax.xaxis.set_major_locator(MultipleLocator(50000))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_: f'{x/1000:g}k' if x else '0'))
        ax.grid(axis='x',color='#dbe2e5',zorder=0)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():spine.set_visible(False)
        ax.set_xlabel('可持续 QPS',fontsize=9,color='#455b68')
    ax=axes[2]
    ax.axis('off')
    ax.set_title('100M 向量',loc='left',fontsize=13,weight='bold',pad=10)
    ax.text(.015,.83,'超出显存预算',weight='bold',fontsize=14,transform=ax.transAxes,color='#82583b')
    ax.text(.015,.65,'仅常驻索引数组就需要',fontsize=10,transform=ax.transAxes)
    ax.text(.015,.48,f"7-bit     {cap[1]['index_arrays_bytes']/2**30:.2f} GiB\n1-bit       {cap[0]['index_arrays_bytes']/2**30:.2f} GiB",fontsize=11,linespacing=1.5,transform=ax.transAxes,va='center')
    ax.text(.015,.19,'显存预算     7.00 GiB',fontsize=11,weight='bold',transform=ax.transAxes)
    fig.text(.019,.042,'实心柱为本机实测，斜线柱为 GPU 实测与 HBF 读模拟的组合。两组柱图使用相同横轴。',fontsize=9,color='#526a78')
    for ext in ('png','pdf'):fig.savefig(OUT/f'laion-scale.{ext}',dpi=190,facecolor='white')
    plt.close(fig)
    for r in rows[:len(limits)]:print(r['millions'],r['system'],r['qps'],round(r['mean_ms'],2),r['recall_at_10'])
if __name__=='__main__':run()

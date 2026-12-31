"""Plot E2E qualified throughput next to measured model bandwidth."""
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt

FIG=Path(__file__).resolve().parents[1]/'figure'
Q=(8,16,32,64,128,256)

def read(name):
    with (FIG/name).open() as src:
        return list(csv.DictReader(src))

def main():
    for weight in ('Regular','Bold'):
        font_manager.fontManager.addfont(f'/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc')
    plt.rcParams.update({'font.family':['Noto Sans CJK JP','DejaVu Sans'],'pdf.fonttype':42})
    all_points=read('hbf30_qd_summary.csv')
    results={(row['policy'],int(float(row['qd']))):row for row in all_points if row['policy'] in ('serial','pipeline')}
    media={int(row['qd']):float(row['active_GBps']) for row in read('hbf30_media.csv') if row['batch']=='4'}
    assert all((mode,q) in results for mode in ('serial','pipeline') for q in Q)
    fig,axes=plt.subplots(1,2,figsize=(11.7,5.1))
    fig.subplots_adjust(left=.078,bottom=.18,right=.96,top=.74,wspace=.30)
    colors=['#3c6184','#c15a32']
    fig.text(.035,.925,'LAION 30M 上，提高取页队深能带来多少吞吐？',weight='bold',fontsize=19,color='#183443')
    fig.text(.036,.856,'单卡 7 GiB  ·  Recall@10 96.56%  ·  平均响应时间 ≤ 10 ms  ·  每查询完整精排 256 个候选',fontsize=11,color='#34515e')
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
        ax.spines[['left','bottom']].set_color('#b3c3c8')
        ax.tick_params(length=0,pad=5)
        ax.grid(axis='y',color='#e1e8ea',lw=.8)
        ax.set_xscale('log',base=2)
        ax.set_xticks(Q,labels=[str(q) for q in Q]);ax.set_xlabel('HBF 全局 QD')
    for mode,color,label,marker in zip(('serial','pipeline'),colors,('串行整批','跨查询自然流水'),('o','s')):
        data=[results[mode,q] for q in Q]
        axes[0].plot(Q,[float(r['completed_qps']) for r in data],marker=marker,c=color,lw=2,label=label)
        axes[1].plot(Q,[float(r['completed_page_GBps']) for r in data],marker=marker,c=color,lw=1.8,label=label+' · 端到端')
    axes[1].plot(Q,[media[q] for q in Q],c='#267d72',marker='D',ls='--',label='仅介质活跃期 · 固定 batch 4')
    paired=[r for r in read('hbf30_paired_trials.csv') if r['comparison']=='paired qualified peak']
    assert len(paired)==2
    for ax,key in zip(axes,('completed_qps','completed_page_GBps')):
        ax.plot([256],[mean(float(r[key]) for r in paired)],marker='^',color='#8a6290',
                ms=8,mec='white',mew=.6,ls='',label='主动配对 · QD256')
    zero=max(float(r['completed_qps']) for r in all_points if r['policy']=='zero')
    axes[0].axhline(zero,ls=':',lw=1.6,color='#65797b',label=f'取页时间置零 · {zero:.0f} QPS')
    axes[0].set_ylabel('完成查询数 / 秒');axes[0].set_ylim(0,zero*1.1)
    axes[1].set_ylabel('页读取带宽（GB/s）');axes[1].set_yscale('log')
    axes[1].set_yticks([1,2,5,10,20,40],labels=['1','2','5','10','20','40'])
    axes[1].set_ylim(.8,54)
    for ax in axes: ax.legend(loc='best',frameon=False,fontsize=9)
    fig.text(.036,.047,'GPU 与软件阶段来自本机实测。HBF 模型为 2 通道、共 32 个 bank、2.72 µs 冷读。每个点采用该策略通过两条独立轨迹复核的最高测试负载。',fontsize=9,color='#456170')
    for ext in ('png','pdf'): fig.savefig(FIG/f'hbf30_qd.{ext}',dpi=165)
    plt.close(fig)
if __name__=='__main__': main()

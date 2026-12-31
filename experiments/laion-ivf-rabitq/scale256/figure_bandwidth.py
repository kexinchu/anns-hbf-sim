"""Plot native SLO points and conditional latency at equal second-tier traffic."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

FIG = Path(__file__).resolve().parent / 'figure'
SYSTEMS = {'vram-exact':'全显存', 'dram':'GPU + DRAM', 'nvme':'GPU + NVMe',
           'hbf-256':'HBF 固定 256', 'hbf-feedback-all':'HBF 按页反馈'}
SIZES = (1, 10, 30)
COLORS = ('#254a5d', '#277d79', '#b76723')


def records(file):
    with (FIG / file).open() as f:
        return list(csv.DictReader(f))


def value(ax, x, y, label, color, open_circle=False):
    ax.scatter(x, y, s=32, facecolors='white' if open_circle else color,
               edgecolors=color, linewidths=1.35, zorder=4)
    right = x < (ax.get_xlim()[1] / 3.2)
    ax.annotate(label, (x,y), xytext=(6 if right else -6,0),
                textcoords='offset points', ha='left' if right else 'right',
                va='center', fontsize=8.3, color='#243f49')


def status(ax,y,label):
    ax.text(.025,y,label,transform=ax.get_yaxis_transform(),ha='left',
            va='center',color='#667783',fontsize=8)


def main():
    for weight in ('Regular','Bold'):
        font_manager.fontManager.addfont(f'/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc')
    plt.rcParams.update({'font.family':['Noto Sans CJK JP','DejaVu Sans'],'pdf.fonttype':42})
    bandwidth = {(int(r['millions']),r['system']):r for r in records('bandwidth.csv')}
    matched = {(int(r['millions']),r['system']):r for r in records('matched_bandwidth.csv')
               if r['scenario']=='matched achieved rate' and float(r['target_MBps'])==80}
    fig, axes = plt.subplots(1,3,figsize=(13.4,8.5),sharey=True)
    fig.subplots_adjust(left=.16,right=.98,bottom=.14,top=.80,wspace=.22)
    fig.text(.031,.946,'LAION 单卡检索的吞吐、带宽与延迟',fontsize=22,weight='bold',color='#193744')
    fig.text(.031,.899,'7 GiB 显存预算  ·  Recall@10 ≥ 95%  ·  平均响应时间 ≤ 10 ms  ·  IVF–RaBitQ 粗排 256 个候选，全部读取原始向量并精排',
             fontsize=10.5,color='#3c596a')
    domains = [(30,100000),(.05,10),(.25,36)]
    ticks = [([100,1000,10000,100000],['100','1k','10k','100k']),
             ([.1,1,10],['0.1','1','10']),([.5,1,5,10,30],['0.5','1','5','10','30'])]
    titles = ['满足延迟目标的吞吐','达标点的读取带宽','等二级读流量的响应时间']
    units = ['完成 QPS（标签附平均延迟）','二级读流量 / 有效精排载荷（GB/s）','平均 ms · 80 MB/s 到达负载回放']
    ylabels = []
    yticks = []
    for ax,limits,(locs,labels),title,unit in zip(axes,domains,ticks,titles,units):
        ax.set_xscale('log'); ax.set_xlim(limits);ax.set_ylim(17.35,-.7)
        ax.set_xticks(locs,labels);ax.tick_params(axis='both',which='both',length=0,labelsize=9)
        ax.grid(axis='x',color='#e2e9eb',lw=.7);ax.set_axisbelow(True)
        ax.set_title(title,loc='left',fontsize=13,weight='bold',pad=11,color='#193744')
        ax.set_xlabel(unit,fontsize=9.5,labelpad=6,color='#3c596a')
        for spine in ax.spines.values():spine.set_visible(False)
    axes[2].axvline(10,ls='--',color='#b67a4d',lw=1)
    for i,n in enumerate(SIZES):
        head=6*i
        hit=float(bandwidth[n,'hbf-256']['recall_at_10'])
        for ax in axes:ax.axhspan(head-.38,head+.38,color='#edf3f3',lw=0)
        axes[0].text(.02,head,f'{n}M   ·   Recall@10 {hit:.2%}',transform=axes[0].get_yaxis_transform(),
                     fontsize=9.5,color='#254a5d',weight='bold',va='center')
        for j,(key,name) in enumerate(SYSTEMS.items(),1):
            y=head+j;yticks.append(y);ylabels.append(name)
            row=bandwidth[n,key];replay=matched[n,key]
            if row['status'].endswith('capacity'):
                label='超出显存容量' if key=='vram-exact' else '超出本机主存容量'
                status(axes[0],y,label)
                continue
            if row['status']=='qualified':
                qps=float(row['completed_qps']);lat=float(row['mean_ms'])
                value(axes[0],qps,y,f'{qps:,.0f} · {lat:.1f} ms',COLORS[0],key.startswith('hbf'))
            else:
                status(axes[0],y,f"低负载 {float(row['mean_ms']):.1f} ms，未达标")
            if key=='vram-exact':
                status(axes[1],y,f"0 / {float(row['rerank_useful_gbs']):.2f} · 显存精排")
                status(axes[2],y,'无二级读取')
                continue
            if row['status']=='qualified':
                gbps=float(row['path_read_gbs'])
                value(axes[1],gbps,y,f"{gbps:.2f} / {float(row['rerank_useful_gbs']):.2f}",COLORS[1],key.startswith('hbf'))
            else:status(axes[1],y,'无达标工作点')
            ms=float(replay['mean_ms'])
            value(axes[2],ms,y,f'{ms:.2f}',COLORS[2],True)
    axes[0].set_yticks(yticks,ylabels)
    fig.text(.031,.061,'左、中图使用已复核的原始工作点。HBF 为空心点，包含实测 GPU 与软件开销和模拟介质时间。中图圆点按二级路径请求字节计数，斜线后为每秒精排的完整向量字节数。',fontsize=9,color='#405a65')
    fig.text(.031,.031,'右图使用同批服务时间回放等读流量，竖虚线为延迟目标。HBF 配置为 QD 8、32 个 bank、4 KiB 页，冷页模型上限约 10 GB/s。',fontsize=9,color='#405a65')
    for ext in ('pdf','png'):
        fig.savefig(FIG / f'scale_bandwidth.{ext}',dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()

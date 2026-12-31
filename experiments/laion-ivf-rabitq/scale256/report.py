"""Build the three-scale figure from completed, independently gated trials."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator
from matplotlib import font_manager
from service import MODES, OUT

FIG=Path(__file__).resolve().parent/'figure'
LABEL=['全显存','GPU + DRAM','GPU + NVMe','HBF 固定 256','HBF 按页反馈']
COLOR=['#263b55','#427b91','#937c68','#007e76','#d0782b']
def read(p):return json.loads(p.read_text())
def rows():
    result=[]
    for n in (1,10,30):
        for m in MODES:
            row=dict(millions=n,system=m)
            if n>1 and m=='vram-exact':row['status']='VRAM capacity'
            elif n==30 and m=='dram':row['status']='DRAM capacity'
            else:
                loaded=read(OUT/f'{n}m.{m}.load.json')
                assert 'confirmation' in loaded
                op=loaded['best']
                batch=op['b'] if op else 1
                sample=read(OUT/f'{n}m.{m}.{batch}.json')
                assert sample['peak']<=7 and loaded['peak']<=7
                row.update(status='qualified' if op else 'no qualifying rate tested',
                           batch=batch,nprobe=sample['p'],recall_at_10=sample['recall'],
                           exact_vectors=256,raw_pages_per_query=sample['pages'] if m not in ('dram','vram-exact') else None,
                           code_pages_per_query=sample['code_pages'],service_ms=np.mean(sample['times']),
                           media_batch_ms=sample['media_ms'] if m.startswith('hbf') else None,
                           code_media_batch_ms=sample.get('code_media_ms',0) if m.startswith('hbf') else None,
                           peak_observed_gib=max(loaded['peak'],sample['peak']))
                if not op and 'light_load' in loaded:
                    light=loaded['light_load']
                    row.update(light_load_offered=light['rate'],light_load_mean_ms=np.mean([t['lat_ms'] for t in light['trials']]))
                if op:
                    trials=op['trials']
                    row.update(offered_qps=op['rate'],completed_qps=np.mean([t['completed_qps'] for t in trials]),
                               mean_ms=np.mean([t['lat_ms'] for t in trials]),
                               max_mean_ms=max(t['lat_ms'] for t in trials))
                    assert row['max_mean_ms']<=10 and row['recall_at_10']>=.95
            result.append(row)
    for n in (1,10,30):
        estimates={r['recall_at_10'] for r in result if r['millions']==n and 'recall_at_10' in r}
        assert len(estimates)==1 and min(estimates)>=.95
        traces=list(OUT.glob(f'{n}m.p*.final.npz' if n==30 else f'{n}m.p*.shared.npz'))
        assert len(traces)==1
        with np.load(traces[0]) as f: ids=f['ids']
        assert ids.shape==(1280,256) and ids.min()>=0 and ids.max()<n*1_000_000
        assert np.all(np.diff(np.sort(ids,axis=1),axis=1)>0)
        for f in OUT.glob(f'{n}m.hbf-256.[0-9]*.json'):
            fixed=read(f);feedback=read(f.with_name(f.name.replace('hbf-256','hbf-feedback-all')))
            assert fixed['pages']==feedback['pages'] and fixed['code_pages']==feedback['code_pages']
    return result

def plot(data):
    FIG.mkdir(exist_ok=True)
    fields=list(dict.fromkeys(k for r in data for k in r))
    with (FIG/'scale.csv').open('w') as f:
        writer=csv.DictWriter(f,fields);writer.writeheader();writer.writerows(data)
    for weight in ('Regular','Bold'):
        font_manager.fontManager.addfont(f'/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc')
    plt.rcParams.update({'font.family':['Noto Sans CJK JP','DejaVu Sans'],'pdf.fonttype':42})
    fig,axes=plt.subplots(1,3,figsize=(13.4,4.85),sharey=True)
    fig.subplots_adjust(left=.15,right=.99,bottom=.23,top=.70,wspace=.16)
    fig.text(.017,.93,'固定显存与延迟预算下的 LAION 检索吞吐',size=20,weight='bold',color='#183447')
    fig.text(.018,.85,'IVF–RaBitQ  →  256 个完整向量精排  →  Top-10     |     显存 7 GiB     |     Recall@10 ≥ 95%     |     平均响应时间 ≤ 10 ms',size=11,color='#435668')
    for ax,n in zip(axes,(1,10,30)):
        hit=next(r['recall_at_10'] for r in data if r['millions']==n and 'recall_at_10' in r)
        ax.set_title(f'{n}M   ·   Recall@10 {hit:.2%}',loc='left',weight='bold',y=1.02)
        ax.set_xscale('log')
        qualified=[r['completed_qps'] for r in data if r['status']=='qualified']
        xmin=10**np.floor(np.log10(min(qualified)))/1.1
        xmax=10**np.ceil(np.log10(max(qualified)))*1.15
        ax.set_xlim(xmin,xmax);ax.set_ylim(4.6,-.6)
        ax.set_yticks(range(5),LABEL)
        ax.grid(axis='x',color='#e3e8eb')
        ax.tick_params(axis='both',length=0,labelsize=9)
        ax.xaxis.set_major_locator(LogLocator(base=10,numticks=8))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x/1000:g}k' if x>=1000 else f'{x:g}'))
        for spine in ax.spines.values():spine.set_visible(False)
        for y,r in enumerate(t for t in data if t['millions']==n):
            if r['status']!='qualified':
                txt={'VRAM capacity':'超出显存容量','DRAM capacity':'超出本机 DRAM 容量','no qualifying rate tested':'测试负载均未达标'}[r['status']]
                if 'light_load_mean_ms' in r:txt+=f" · 低负载 {r['light_load_mean_ms']:.1f} ms"
                ax.text(.018,y,txt,transform=ax.get_yaxis_transform(),color='#626d78',size=9,va='center')
                continue
            x=r['completed_qps']
            ax.plot([xmin,x],[y,y],color=COLOR[y],alpha=.40,lw=2)
            ax.scatter([x],[y],s=68,facecolors='white' if y>=3 else COLOR[y],edgecolors=COLOR[y],lw=2,zorder=3)
            side=-1 if x>np.sqrt(xmax*xmin) else 1
            ax.annotate(f'{x:,.0f}  ·  {r["mean_ms"]:.1f} ms',(x,y),xytext=(side*7,-8),textcoords='offset points',
                        ha='right' if side<0 else 'left',size=9,weight='bold',color=COLOR[y])
        ax.set_xlabel('完成 QPS（对数轴）',fontsize=9)
    fig.text(.018,.082,'数据标签为完成 QPS 和平均端到端延迟。实心点为本机实测，空心点结合本机 GPU、软件开销与 HBF 模拟时序。',size=9,color='#44586a')
    fig.text(.018,.035,'30M 的 NVMe 和 HBF 同时提供溢出的 RaBitQ 长码。两种 HBF 调度均读取并精排每个查询的全部 256 个候选。',size=9,color='#44586a')
    for ext in ('pdf','png'):fig.savefig(FIG/f'scale.{ext}',dpi=190)
if __name__=='__main__':plot(rows())

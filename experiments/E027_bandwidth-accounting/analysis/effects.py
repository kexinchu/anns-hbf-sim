"""Rebuild the B64/W2 paired results and figure from archived tables, without any simulation."""
import csv
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.append(str(ROOT / 'build/tier-frontier/plot-lib'))
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt

def row(experiment, file, **keys):
    path, = (ROOT / 'experiments').glob(f'E{experiment:03}_*/{file}')
    with path.open() as src:
        item, = [r for r in csv.DictReader(src) if all(r[k] == str(v) for k, v in keys.items())]
    if 'recall' in item:
        assert math.isclose(float(item['recall']), 9735/10240)
    for k, v in [('b',64),('w',2)]:
        if k in item:
            assert float(item[k]) == v
    assert float(item.get('vram_gib',0)) <= 7 and float(item['mean_ms']) <= 10
    return dict(qps=float(item['qps']), gbs=float(item['useful_gbs']),
                source=str(path.relative_to(ROOT)), where=str(keys))

pairs = []
def pair(label, before, after):
    q0,q1 = before['qps'],after['qps']
    pairs.append(dict(method=label, qps_before=q0, qps_after=q1,
                      qps_change_pct=100*(q1/q0-1), saved_us_per_64=64e6*(1/q0-1/q1),
                      useful_gbs_before=before['gbs'], useful_gbs_after=after['gbs'],
                      source_before=before['source'], select_before=before['where'],
                      source_after=after['source'], select_after=after['where']))

def front(key, run='confirm'):
    return row(21,'analysis/anchors.csv',run=run,key=key+'_2048_2_2_0_0')
def split(key):
    return row(22,'analysis/sweep.csv',run='confirm-001',key=key+'_span')
def slots(variant):
    return row(18,'analysis/paired.csv',b=64,variant=variant+'_4gib')
def feed(mode):
    return row(19,'analysis/factor.csv',b=64,mode=mode+'_reserve')
def shared(key):
    return row(25,'analysis/sweep.csv',key=f'confirm-001_{key}_{key}_span')
def project(key):
    return row(23,'analysis/primary.csv',ref_run='confirm-001',path='span',mode=key)
def blocks(key):
    return row(24,'analysis/sweep.csv',mode=key)
parallel = row(22,'analysis/sweep.csv',run='parallel-001',key='confirm-001_parallel_cold_span')
for r in (shared('base'),project('base'),blocks('old_0')):
    assert math.isclose(r['qps'],parallel['qps'])
span = front('graph_span')
bank = row(21,'results/bank-replay-001/raw/bank.csv',run='main-001',path='span',charge='projected')
pair('GPU 生成并发布页表', front('paired_full'), front('graph_full'))
pair('共享池内分两段精排', slots('whole'), slots('stream'))
pair('按页内连续范围回传', front('graph_full'), span)
pair('并行确定分段边界', split('control'), parallel)
pair('按列表归属去重', parallel, split('head'))
pair('取消段间排空',feed('drain'),feed('continuous'))
pair('按 bank 轮转发页',front('graph_span','window'),bank)
pair('物理重排与 64 页块下界',blocks('old_0'),blocks('new_64'))
pair('按到达顺序逐页分派',slots('stream'),row(19,'analysis/same_pool.csv',b=64,mode='arrival'))
pair('物理页共享四行码',shared('base'),shared('fine'))
pair('页投影与阈值反馈',project('base'),project('pca_fb'))
# Only these four transitions share one continuous sequence of controls.
chain=[front('paired_full'), front('graph_full'), span, parallel, split('head')]
assert math.isclose(span['qps'], split('control')['qps'])
assert math.isclose(span['gbs'], split('control')['gbs'])
stages=['整页旧前端重测','GPU 生成并发布页表','连续范围回传','并行分段（默认）','列表归属去重（可选）']
times=[64e6/r['qps'] for r in chain]
with (HERE/'sequence.csv').open('w',newline='') as f:
    out=csv.writer(f)
    out.writerow(['stage','qps','useful_gbs','cycle_us','saved_vs_previous_us','gain_vs_previous_pct','gain_vs_start_pct','source','where'])
    for i,(label,r) in enumerate(zip(stages,chain)):
        prev=max(i-1,0)
        out.writerow([label,r['qps'],r['gbs'],times[i],times[prev]-times[i],
                      100*(times[prev]/times[i]-1),100*(times[0]/times[i]-1),r['source'],r['where']])
print('Default cycle saving, GPU front end share',times[0]-times[3],(times[0]-times[1])/(times[0]-times[3]))
with (HERE/'effects.csv').open('w',newline='') as f:
    out = csv.DictWriter(f,fieldnames=pairs[0].keys())
    out.writeheader()
    out.writerows(pairs)

for weight in ('Regular','Bold'):
    font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-'+weight+'.ttc')
ink,grey,teal,rust,rule='#15334A','#516977','#007B70','#B3441A','#DCE5E8'
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':12,'text.color':ink,
                     'pdf.fonttype':3,'axes.unicode_minus':False})
fig=plt.figure(figsize=(13.3,8.25))
fig.text(.046,.927,'哪些改动缩短了每批处理时间？',fontsize=22,weight='bold')
fig.text(.047,.874,'LAION 30M   /   单副本 SPANN p35   /   B64、W2   /   7 GiB   /   Recall@10 95.068%   /   H200 + HBF 条件模拟',color=grey)
ax=fig.add_axes([.49,.164,.376,.62])
ax.set_xlim(-665,905)
ax.set_ylim(len(pairs)-.5,-.5)
ax.axis('off')
ax.axvline(0,color='#869BA4',lw=1)
for x,title,align in [(.047,'改动','left'),(.35,'QPS  对照 → 改动后','center'),(.675,'每批净节省时间（µs）','center'),(.954,'QPS 变化','right')]:
    fig.text(x,.811,title,color=grey,ha=align,fontsize=11,weight='bold')
for i,r in enumerate(pairs):
    time=r['saved_us_per_64']
    color=teal if time>0 else rust
    y=.164+.62*(1-(i+.5)/len(pairs))
    ax.barh(i,time,color=color,height=.45)
    ax.text(time+(17 if time>0 else -17),i,f'{time:+.1f}',va='center',ha='left' if time>0 else 'right',fontsize=11,color=color)
    fig.text(.047,y,r['method'],va='center')
    fig.text(.35,y,f"{r['qps_before']:,.0f}  →  {r['qps_after']:,.0f}",va='center',ha='center')
    fig.text(.954,y,f"{r['qps_change_pct']:+.2f}%",va='center',ha='right',color=color,weight='bold')
for y in (.793,.164+.62*(1-6/len(pairs)),.153):
    fig.add_artist(plt.Line2D([.046,.955],[y,y],transform=fig.transFigure,color=rule))
fig.text(.047,.096,'正值表示每完成 64 条查询节省的时间，负值表示额外耗时。每行分别与原实验对照配对，增益不可累加。',fontsize=10.6,color=grey)
fig.text(.047,.052,'GPU 发布采用同轮重测对照。逐页分派固定 4 GiB 共享池。列表归属去重的微小收益对 HBM 争用假设敏感。',fontsize=10.6,color=grey)
for ext in ['png','pdf']:
    fig.savefig(HERE.parent/'figures'/('effects.'+ext),dpi=145)
print('PASS',len(pairs),'comparisons')

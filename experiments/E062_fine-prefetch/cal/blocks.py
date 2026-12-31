"""The block clock and the batch clock span different intervals. Keep them separate."""
import sys
from statistics import mean
from common import *
sys.path.append(str(ROOT/'build/tier-frontier/plot-lib'))
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager
from matplotlib.patches import Rectangle
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,
                       'axes.spines.left':False,'axes.spines.bottom':False,'axes.unicode_minus':False})
font='/usr/share/fonts/opentype/noto/NotoSansCJK-'
def cn(b=False):return font_manager.FontProperties(fname=font+('Bold' if b else 'Regular')+'.ttc')
series=[
 ('base-001','base','1 GiB    固定 3 块'),
 ('fixed-001','cal-l48','64 MiB   固定 48 块'),
 ('fixed-001','cal-l3','64 MiB   固定 3 块'),
 ('dynamic-001','cal-p3','64 MiB   按阶段调节'),
 ('dynamic-001','cal-w2-5','64 MiB   看下一块就绪'),
 ('load-001','cal-a2-5','64 MiB   再看回写占比')]
priced='--priced' in sys.argv
prefix='priced' if priced else 'blocks'
if priced:
    series[2]=('edges-001','cal-l64','64 MiB   固定 64 块')
    series[4]=('measured-001','cal-w2-5s51','64 MiB   看下一块就绪')
    series[5]=('measured-001','cal-a2-5s137','64 MiB   再看回写占比')
out=[]
for run,name,label in series:
    fetch=[];queue=[];work=[];first=[];wall=front=score=recv=0
    for rep in (0,1):
        def raw(f):return pinned(E/'results'/run,f'{name}/r{rep}/{f}')
        for g in rows(raw('groups.csv')):
            a,b,c,d=[int(g[x]) for x in ('first','ready','start','end')]
            assert a<b<=c<=d
            fetch.append((b-a)/TICKS);queue.append((c-b)/TICKS);work.append((d-c)/TICKS)
            if g['group']=='0':first.append(fetch[-1])
        for p in rows(raw('phase.csv')):
            v=int(p['rx']);recv+=v
            if p['phase']=='front':front+=v
            if p['phase']=='score':score+=v
            wall+=int(p['end'])-int(p['begin'])
    assert recv==2*4096*N and len(first)==32
    out.append(dict(run=run,name=name,blocks=len(fetch),first_fill_us=mean(first),fill_us=mean(fetch),
        queued_us=mean(queue),compute_us=mean(work),held_us=mean(fetch)+mean(queue)+mean(work),
        rx_route_us=front/(32*TICKS),rx_score_us=score/(32*TICKS),rx_other_us=(recv-front-score)/(32*TICKS),qps=2048*3e12/wall))
save(E/f'cal/{prefix}.csv',out)
ink='#142d45';muted='#496277';sea='#00796f';rust='#bc5329';blue='#275c87';slate='#a9bdcf'
fig=plt.figure(figsize=(14.3,6.5),facecolor='white')
def text(x,y,s,sz,b=False,c=ink,ha='left'):
    fig.text(x,y,s,fontsize=sz,fontproperties=cn(b),color=c,ha=ha,va='center')
text(.035,.938,'64 MiB 缩短单块取数时间，预取太深会增加槽内排队',20,True)
cost='后三行决策分别计 50、51、137 ns/块' if priced else '动态判断统一计 50 ns/块'
text(.035,.868,'LAION 30M   /   SPANN   /   B64 · W2   /   H200 + SG3 只读模拟   /   7 GiB   /   每个额外块至少计 2 µs，'+cost,11.5,c=muted)
def legend(x,y,s,c):
    fig.add_artist(Rectangle((x,y-.009),.010,.018,facecolor=c,transform=fig.transFigure))
    text(x+.015,y,s,10.2,c=muted)
text(.210,.775,'平均每块占槽多久（µs）',13,True)
text(.600,.775,'每批回写在哪个窗口发生（µs）',13,True)
text(.966,.775,'QPS',13,True,ha='right')
legend(.210,.714,'收齐',sea);legend(.274,.714,'到齐后排队',rust);legend(.378,.714,'处理至释放',blue)
legend(.600,.714,'路由',sea);legend(.665,.714,'精排核心',blue);legend(.753,.714,'其余',slate)
ax1=fig.add_axes([.210,.195,.34,.485]);ax2=fig.add_axes([.60,.195,.293,.485])
for ax,limit,xticks in [(ax1,1940,[0,500,1000,1500]),(ax2,1000,[0,250,500,750,1000])]:
    ax.set_xlim(0,limit);ax.set_ylim(5.5,-.5);ax.set_yticks([]);ax.set_xticks(xticks)
    ax.tick_params(length=0,pad=4,colors=muted,labelsize=10)
    ax.set_axisbelow(True);ax.grid(axis='x',color='#e2ebf0',lw=.8)
for i,(d,(_,k,label)) in enumerate(zip(out,series)):
    y=.195+.485*(5.5-i)/6
    text(.035,y,label,11.4,i==0)
    text(.966,y,f"{d['qps']:,.0f}",12,True,ha='right')
    left=0
    for key,color in [('fill_us',sea),('queued_us',rust),('compute_us',blue)]:
        value=d[key];ax1.barh(i,value,left=left,height=.55,color=color)
        if value>225:ax1.text(left+value/2,i,f'{value:,.0f}',color='white',weight='bold',ha='center',va='center',fontsize=10)
        left+=value
    ax1.text(left+26,i,f'{left:,.0f}',ha='left',va='center',fontsize=10.5,color=ink,weight='bold')
    left=0
    for key,color in [('rx_route_us',sea),('rx_score_us',blue),('rx_other_us',slate)]:
        value=d[key];ax2.barh(i,value,left=left,height=.55,color=color)
        if value>100 and color!=slate:ax2.text(left+value/2,i,f'{value:,.0f}',color='white',weight='bold',ha='center',va='center',fontsize=10)
        left+=value
text(.035,.097,'左图从每块首个请求发出计至精排释放，多个块可以同时占槽。右图按回写与 GPU 阶段的重叠时长归类，每批合计 986.4 µs。',10.75,c=muted)
text(.035,.049,'路由时放宽至 16 块。精排时新块准入依次为固定 3 块、下块已齐时从 5 收至 2 块、再要求上块回写占比达到 50% 才收紧。已发请求继续完成。',10.75,c=muted)
fig.savefig(E/f'cal/{prefix}.png',dpi=140)

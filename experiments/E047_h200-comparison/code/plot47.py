"""Static figures from the E047 sweep and E039 reference replay."""
from record import *
import csv,math
import numpy as np
sys.path.append(str(ROOT/'build/tier-frontier/plot-lib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter,NullLocator
from matplotlib.lines import Line2D
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#abbaca',
    'axes.labelcolor':'#354860','text.color':'#17273b','xtick.color':'#354860','ytick.color':'#354860','pdf.fonttype':42})
sty={'spann':('#087c6b','o','SPANN'),'ivf':('#21599c','s','IVF–RaBitQ'),'bang':('#c45529','D','BANG'),
     'fusion':('#874991','^','FusionANNS stop'),'rummy':('#917311','v','RUMMY-style'),'strong':('#344962','o','SPANN optimized')}
src,dest=map(Path,sys.argv[1:]);dest.mkdir(parents=True,exist_ok=True)
def read(name):
    with (src/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def finish(fig,name):
    for e in ['pdf','png']:fig.savefig(dest/f'{name}.{e}',dpi=160,facecolor='white')
    plt.close(fig)
def plot():
    rr=read('best')+read('strong')
    fig,aa=plt.subplots(1,3,figsize=(14.6,5.9))
    fig.subplots_adjust(left=.19,right=.97,wspace=.28,bottom=.17,top=.72)
    fig.text(.036,.9,'LAION 30M    /    Throughput and HBF data delivery',weight='bold',size=21)
    fig.text(.036,.836,'Modeled H200 + SG3 HBF    ·    7 GiB    ·    Recall@10 ≥ 95%    ·    Mean response ≤ 10 ms    ·    GPU FTL',color='#45566e',size=13)
    for j,(ax,k,title) in enumerate(zip(aa,['qps','useful_GBs','any_pct'],['Queries per second','Distinct vectors  ·  GB/s','Any channel sending  ·  %'])):
        data=[float(r[k]) for r in rr];top=max(data)
        ax.axhline(4.56,c='#aab7c4',lw=.9,ls='--')
        ax.set_ylim(5.6,-.55);ax.set_title(title,loc='left',weight='bold',pad=14,fontsize=12)
        ax.set_yticks(range(6),[sty[r['method']][2]+'   '+r['B']+' / '+r['W'] for r in rr] if not j else ['']*6)
        ax.tick_params(axis='y',length=0,pad=10)
        if j==1:
            ax.set_xscale('log');ax.set_xlim(.6,6800);ax.set_xticks([1,10,100,1000],['1','10','100','1,000']);ax.xaxis.set_minor_locator(NullLocator())
        elif j==0:
            ax.set_xlim(0,1.29*top);ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x/1000:g}k'))
        else:ax.set_xlim(0,100)
        ax.grid(axis='x',c='#dfe7ef',zorder=0);ax.set_axisbelow(True)
        for i,(r,val) in enumerate(zip(rr,data)):
            col=sty[r['method']][0]
            ax.hlines(i,.6 if j==1 else 0,val,color=col,linewidth=3.7)
            ax.plot(val,i,'o',ms=7,markerfacecolor=col if i<5 else 'white',markeredgewidth=2,markeredgecolor=col)
            num=f'{val:,.0f}' if not j else (f'{val:,.2f}' if val<10 else f'{val:,.1f}')
            ax.annotate(num,(val,i),xytext=(8,0),textcoords='offset points',va='center',size=10.7,weight='bold',color=col)
    fig.text(.037,.068,'Labels show batch size / in-flight batches.  The separate reference uses two streaming slots.  Vector bandwidth uses a log scale.',size=11,color='#44566d')
    finish(fig,'comparison')
def sweep():
    rr=read('grid')
    fig,axes=plt.subplots(2,3,figsize=(14.6,8.0))
    fig.subplots_adjust(left=.073,right=.97,wspace=.26,bottom=.119,top=.79,hspace=.48)
    fig.text(.055,.925,'LAION 30M    /    Throughput across batch sizes',weight='bold',size=21)
    fig.text(.055,.868,'H200 + SG3 HBF simulation    ·    7 GiB    ·    Mean response ≤ 10 ms    ·    Filled markers meet the target',size=12.5,color='#44566e')
    colors=['#204b7c','#008572','#b85023','#794885','#927b24','#59738b','#657243']
    ws=sorted(set(int(r['W']) for r in rr))
    for m,ax in zip(['spann','bang','ivf','fusion','rummy'],axes.flat):
        ax.set_title(sty[m][2],loc='left',weight='bold',pad=7)
        ax.set_xscale('log',base=2);ax.set_xlim(.78,1320);ax.set_xticks([1,4,16,64,256,1024],['1','4','16','64','256','1,024'])
        ax.grid(axis='y',c='#dce4ed');ax.set_axisbelow(True);ax.set_ylim(bottom=0,auto=True)
        for w,col in zip(ws,colors):
            p=[r for r in rr if r['method']==m and int(r['W'])==w and r['qps']]
            if not p:continue
            ax.plot([int(r['B']) for r in p],[float(r['qps'])/1000 for r in p],color=col,lw=1.3)
            for r in p:
                ax.plot(int(r['B']),float(r['qps'])/1000,marker='o',ms=4.5,mec=col,mfc=col if r['status']=='pass' else 'white')
        best=next(r for r in read('best') if r['method']==m)
        ax.plot(int(best['B']),float(best['qps'])/1000,'*',ms=13,mec='white',mfc='#122038',zorder=5)
        ax.set_ylim(0,ax.get_ylim()[1]*1.07)
    ax=axes.flat[-1];ax.axis('off')
    ax.legend([Line2D([],[],color=c,lw=2,marker='o',ms=6) for c in colors],['W = '+str(w) for w in ws],loc='upper left',frameon=False,ncol=2,title='In-flight batches',title_fontsize=12)
    ax.text(.03,.13,'★   Best point within 10 ms\n○   Above 10 ms\n     Infeasible points omitted',transform=ax.transAxes,linespacing=1.6,color='#3b4b61')
    fig.text(.52,.034,'Batch size',ha='center',size=13)
    fig.text(.016,.45,'Throughput  (thousand QPS)',va='center',rotation=90,size=13)
    finish(fig,'sweep')
plot();sweep()
def budget():
    rr=read('grid')
    fig,ax=plt.subplots(figsize=(10.6,5.7))
    fig.subplots_adjust(left=.09,right=.97,top=.72,bottom=.19)
    fig.text(.08,.893,'How much throughput fits a given latency budget?',size=19,weight='bold')
    fig.text(.08,.829,'LAION 30M   ·   H200 + SG3 simulation   ·   7 GiB   ·   Recall@10 ≥ 95%   ·   Closed loop',size=11.7,color='#44566d')
    for m in ('spann','bang','ivf','fusion','rummy'):
        col,marker,label=sty[m]
        valid=sorted((float(r['mean_ms']),float(r['qps'])/1e3) for r in rr if r['method']==m and r['qps'] and float(r['mean_ms'])<=12)
        pts=[];q=0
        for x,y in valid:
            if y>q:pts.append((x,y));q=y
        xx,yy=zip(*pts)
        ax.step([*xx,12],[*yy,q],where='post',color=col,label=label,lw=2.3)
        ax.scatter(xx,yy,s=22,marker=marker,c=col,zorder=3)
    r=read('strong')[0]
    ax.scatter(float(r['mean_ms']),float(r['qps'])/1e3,s=90,marker='*',c='#17273b',zorder=5)
    ax.annotate('Optimized SPANN  ·  B64 / W2',(float(r['mean_ms']),float(r['qps'])/1e3),xytext=(9,3),textcoords='offset points',va='center',size=10.5)
    ax.axvline(10,ls=':',lw=1.5,c='#72849b')
    ax.set_xlim(0,12);ax.set_ylim(0,46)
    ax.grid(axis='y',color='#dce4ed');ax.set_axisbelow(True)
    ax.set_xlabel('Mean response limit  (ms)');ax.set_ylabel('Best throughput  (thousand QPS)')
    ax.legend(frameon=False,ncol=5,loc='lower left',bbox_to_anchor=(-.02,1.01),columnspacing=1.25,fontsize=10.5)
    fig.text(.09,.042,'Each step is an observed configuration. Gaps indicate that no tested point met the tighter limit.',color='#44566d',size=10.3)
    finish(fig,'latency')
budget()

"""Six-method tradeoffs at observed recall, using only feasible measured-search settings."""
import csv,sys,os
from pathlib import Path
import numpy as np
sys.path.append('build/tier-frontier/plot-lib')
os.environ.setdefault('MPLCONFIGDIR','/tmp/anns-hbf-e057-mpl')
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,ticker
from matplotlib.lines import Line2D
mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,
   'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#8f9da8',
   'xtick.color':'#2c4456','ytick.color':'#2c4456','axes.labelcolor':'#19374b',
   'font.size':11,'axes.axisbelow':True,'axes.linewidth':.85})
A=Path(__file__).resolve().parents[1]/'analysis'
points=list(csv.DictReader((A/'points.csv').open()))
winners={x['point'] for x in csv.DictReader((A/'frontier.csv').open())}
styles=[
    ('cagra','CAGRA-style','#bf3b53','v'),
    ('rummy','RUMMY-style','#c66609','D'),
    ('bang','BANG  (BS = 160)','#34495e','P'),
    ('spann','SPANN','#007d6b','o'),
    ('ivf','IVF–RaBitQ','#245ec3','s'),
    ('fusion','FusionANNS stopping','#874399','^')]
def draw(view,out):
    fig,ax=plt.subplots(figsize=(9.6,6.65))
    fig.subplots_adjust(left=.119,right=.967,bottom=.182,top=.748)
    xmin,xmax,xs={
       'recall-qps':(70,99,[70,75,80,85,90,95,98]),
       'all':(0,100,[0,10,20,30,40,50,60,70,80,90,95,100]),
       'detail':(94,98.6,[94,94.5,95,95.5,96,96.5,97,97.5,98,98.5])
    }[view]
    shown=[x for x in points if xmin<=float(x['recall_at_10_pct'])<=xmax]
    best=[x for x in shown if x['point'] in winners]
    values=[float(x['qps']) for x in shown]
    low,high=.84*min(values),1.16*max(values)
    ticks=[1000,1500,2000,3000,5000,7500,10000,15000,20000,30000,50000,75000,100000,150000,200000,300000,500000,750000,1000000]
    if view=='all':ticks=[t for t in ticks if t not in (1500,7500,15000,75000,150000,750000)]
    ax.set(xlim=(xmin,xmax),yscale='log',ylim=(low,high))
    ax.yaxis.set_major_locator(ticker.FixedLocator([t for t in ticks if low<=t<=high]))
    ax.yaxis.set_minor_locator(ticker.NullLocator())
    ax.yaxis.set_major_formatter(ticker.StrMethodFormatter('{x:,.0f}'))
    ax.set_xticks(xs,labels=[f'{x:g}' for x in xs])
    ax.tick_params(length=3,pad=6,labelsize=10)
    ax.grid(axis='y',color='#dee5ea',linewidth=.76)
    ax.set_xlabel('Achieved Recall@10 (%)',labelpad=8)
    ax.set_ylabel('Simulated end-to-end QPS  (log scale)',labelpad=11)
    ax.axvline(95,color='#758797',linestyle=(0,(2,2.5)),lw=1.15,zorder=1)
    ax.get_xticklabels()[xs.index(95)].set_fontweight('bold')
    handles=[]
    for key,label,color,m in styles:
        def xy(rows):
            rows=sorted([x for x in rows if x['method']==key],key=lambda x:int(x['hits']))
            return ([float(r['recall_at_10_pct']) for r in rows],[float(r['qps']) for r in rows])
        x0,y0=xy([x for x in shown if x['point'] not in winners])
        if x0:ax.scatter(x0,y0,s=19,facecolors='none',edgecolors=color,marker=m,lw=.9,alpha=.68,zorder=2)
        x,y=xy(best)
        assert x and all(t>=u for t,u in zip(y,y[1:]))
        ax.plot(x,y,color=color,lw=1.75,zorder=3)
        sym=dict(color=color,marker=m,markersize=6.2,markeredgewidth=.55,markeredgecolor='white')
        ax.plot(x,y,linestyle='None',zorder=4,**sym)
        handles.append(Line2D([],[],**sym,lw=1.75,label=label))
    fig.legend(handles=handles,ncol=3,loc='upper left',bbox_to_anchor=(.107,.869,.87,.1),
         mode='expand',frameon=False,fontsize=10.3,handlelength=2.5,labelcolor='#223d50',labelspacing=.65)
    fig.text(.118,.941,'Recall and throughput on LAION-30M',fontsize=17,weight='bold',color='#19364c')
    fig.text(.119,.897,'H200 + SG3 HBF simulation    /    7 GiB GPU budget    /    one batch in flight    /    mean latency ≤ 10 ms',
             fontsize=10.5,color='#425d71')
    fig.text(.119,.057,'Batch size is tuned per search setting except for BANG. Each setting uses the same 1,024 queries.',
             fontsize=9.65,color='#385469')
    fig.text(.119,.025,'Lines connect the best tradeoffs for each method. Open markers show other feasible settings.',
             fontsize=9.65,color='#385469')
    print(view,len(shown),len(best),low,high,flush=True)
    for ext in ['png','pdf']:
        fig.savefig(out/f'{view}.{ext}',dpi=220,facecolor='white')
    plt.close(fig)
if __name__=='__main__':
    for view in ['recall-qps','all','detail']:draw(view,Path(sys.argv[-1]))

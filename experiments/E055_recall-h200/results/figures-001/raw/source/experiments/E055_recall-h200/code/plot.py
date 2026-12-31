"""Render the observed pairs only. Never include an interpolated threshold crossing."""
from pathlib import Path
import sys, csv
sys.path.append('build/tier-frontier/plot-lib')
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,ticker
import numpy as np
mpl.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
    'axes.labelcolor':'#192f46','xtick.color':'#31465b','ytick.color':'#31465b',
    'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none','axes.edgecolor':'#93a5b2'})
D=Path(__file__).resolve().parents[1]
points=list(csv.DictReader((D/'analysis/points.csv').open()))
styles=[
 ('spann','SPANN','#007963','o'),
 ('ivf','IVF–RaBitQ','#255bba','s'),
 ('fusion','FusionANNS stopping','#8b438f','^'),
 ('rummy','RUMMY-style','#c26615','D'),
 ('cagra','CAGRA-style','#bd344c','v'),
 ('bang_pq128','BANG · PQ128','#3f5060','P'),
 ('bang_pq224','BANG · PQ224','#596d80','X')]
def draw(view,out):
    fig,ax=plt.subplots(figsize=(10,6.6))
    fig.subplots_adjust(left=.109,right=.969,bottom=.185,top=.755)
    xmin,xmax,lo,hi,xs,ys={
       'recall-qps':(70,99,330,11000,[70,75,80,85,90,95,98],[400,500,750,1000,1500,2000,3000,4000,5000,7500,10000]),
       'all':(0,100,320,39500,[0,10,20,30,40,50,60,70,80,90,95,100],[400,600,1000,1500,2000,3000,5000,7500,10000,15000,20000,30000]),
       'detail':(94,98.6,330,6300,[94,94.5,95,95.5,96,96.5,97,97.5,98,98.5],[400,500,750,1000,1500,2000,2500,3000,4000,5000,6000])
    }[view]
    ax.set(xlim=(xmin,xmax),yscale='log',ylim=(lo,hi))
    ax.yaxis.set_major_locator(ticker.FixedLocator(ys));ax.yaxis.set_minor_locator(ticker.NullLocator())
    ax.yaxis.set_major_formatter(ticker.StrMethodFormatter('{x:,.0f}'))
    ax.set_xticks(xs,labels=[f'{x:g}' for x in xs]);ax.tick_params(length=3,pad=6,labelsize=10)
    ax.grid(axis='y',color='#dfe6ec',linewidth=.78)
    ax.set_xlabel('Achieved Recall@10 (%)',labelpad=8)
    ax.set_ylabel('Simulated end-to-end QPS  (log scale)',labelpad=12)
    ax.axvline(95,color='#697c8a',linestyle=(0,(2,2.8)),lw=1.15,zorder=1)
    ax.get_xticklabels()[xs.index(95)].set_fontweight('bold')
    count=0
    for k,label,color,marker in styles:
        rows=sorted([r for r in points if r['point'].startswith(k)],key=lambda r:int(r['setting'].split('=')[-1]))
        x=np.array([float(r['recall_at_10_pct']) for r in rows]); y=np.array([float(r['qps']) for r in rows])
        mask=(x>=xmin)&(x<=xmax);count+=int(sum(mask))
        ax.plot(x[mask],y[mask],color=color,marker=marker,markersize=5.6,markeredgewidth=.55,
             markeredgecolor='white',linestyle='--' if k=='bang_pq224' else '-',lw=1.65,label=label,zorder=3)
        if k=='cagra':
            extra=np.array([r['grid']=='extra' for r in rows])&mask
            ax.scatter(x[extra],y[extra],marker=marker,s=22,facecolor='white',edgecolor=color,linewidth=1.05,zorder=4)
    handles,labels=ax.get_legend_handles_labels()
    order=[0,3,1,4,2,5,6]
    fig.legend([handles[i] for i in order],[labels[i] for i in order],ncol=4,loc='upper left',
        bbox_to_anchor=(.093,.875),frameon=False,fontsize=10.2,handlelength=2.2,labelcolor='#243c51',columnspacing=1.9)
    fig.text(.107,.942,'Recall and throughput on LAION-30M',fontsize=17,weight='bold',color='#163049')
    fig.text(.108,.899,'H200-class GPU + SG3 HBF simulation    /    7 GiB GPU budget    /    4 queries per batch, one batch in flight',fontsize=10.3,color='#415e75')
    fig.text(.108,.056,f'{count} of {len(points)} simulated configurations shown. Each point uses the same 1,024 queries. The dotted line marks 95% recall.',fontsize=9.45,color='#425f74')
    fig.text(.108,.025,'Open triangles mark additional CAGRA stops. Lines connect tested settings in parameter order.',fontsize=9.45,color='#425f74')
    for ext in ['png','pdf']:
        fig.savefig(out/(view+'.'+ext),dpi=200)
    plt.close(fig)
if __name__=='__main__':
    for view in ['recall-qps','detail','all']:draw(view,Path(sys.argv[1]))

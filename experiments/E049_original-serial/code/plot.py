"""The no-overlap comparison only. Source data are read from analysis/best.csv."""
from record import ROOT,E
import sys,csv
sys.path.append(str(ROOT/'build/tier-frontier/plot-lib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#b3c0ce',
    'axes.labelcolor':'#354860','text.color':'#17273b','xtick.color':'#354860','ytick.color':'#354860','pdf.fonttype':42})
style={'spann':('#087c6b','SPANN'),'ivf':('#21599c','IVF–RaBitQ'),'bang':('#b54d27','BANG'),
     'fusion':('#874991','FusionANNS stop'),'rummy':('#856a09','RUMMY-style')}
with (E/'analysis/best.csv').open() as f:rows=list(csv.DictReader(f))
fig,axes=plt.subplots(1,3,figsize=(14.6,5.45))
fig.subplots_adjust(left=.198,right=.974,wspace=.24,bottom=.21,top=.725)
fig.text(.032,.89,'LAION 30M    /    Five methods without pipelining',weight='bold',size=21)
fig.text(.032,.818,'Modeled H200 + SG3 HBF    ·    GPU FTL    ·    7 GiB    ·    Recall@10 ≥ 95%    ·    Mean ≤ 10 ms    ·    One batch in flight',color='#45566e',size=12.6)
for j,(ax,k,title) in enumerate(zip(axes,['qps','useful_GBs','any_pct'],['Queries per second','Distinct vectors  ·  GB/s  (log)','HBF sending data  ·  % of time'])):
    ax.set_ylim(4.55,-.55);ax.set_title(title,loc='left',weight='bold',pad=14,fontsize=12)
    labels=[style[r['method']][1]+'    B'+r['B']+('*' if float(r['full_mean_ms'])>10 else '') for r in rows]
    ax.set_yticks(range(5),labels if j==0 else ['']*5)
    ax.tick_params(axis='y',length=0,pad=10)
    if j==1:
        ax.set_xscale('log');ax.set_xlim(.55,6000);ax.set_xticks([1,10,100,1000],['1','10','100','1,000']);ax.xaxis.set_minor_locator(NullLocator())
    elif j==0:
        ax.set_xlim(0,52000);ax.set_xticks([0,10000,20000,30000,40000,50000],['0','10k','20k','30k','40k','50k'])
    else:ax.set_xlim(0,55);ax.set_xticks(range(0,51,10))
    ax.grid(axis='x',c='#dfe7ef',zorder=0);ax.set_axisbelow(True)
    for i,r in enumerate(rows):
        val=float(r[k]);col=style[r['method']][0]
        ax.hlines(i,.55 if j==1 else 0,val,color=col,linewidth=3.5)
        ax.plot(val,i,'o',ms=7,color=col)
        ax.annotate(f'{val:,.0f}' if not j else f'{val:,.2f}',(val,i),xytext=(8,0),textcoords='offset points',va='center',size=10.6,weight='bold',color=col)
fig.text(.032,.095,'Each method uses its best tested batch size. Time counts intervals with at least one channel returning data.',size=11,color='#44566d')
fig.text(.032,.042,'* Including the final partial batch brings the mean below 10 ms. Requiring full batches to meet it too selects BANG B384 and IVF B112.',size=11,color='#44566d')
for ext in ('pdf','png'):fig.savefig(E/'figures'/('serial.'+ext),dpi=152,facecolor='white')

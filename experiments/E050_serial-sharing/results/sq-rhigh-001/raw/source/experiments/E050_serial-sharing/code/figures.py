"""Static figure panels for the serial sharing experiment."""
from record import E,ROOT
import sys,csv
import numpy as np
sys.path.append(str(ROOT/'build/tier-frontier/plot-lib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator,FuncFormatter
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#bac5d1',
    'axes.labelcolor':'#354860','text.color':'#17273b','xtick.color':'#354860','ytick.color':'#354860','pdf.fonttype':42})
order=['bang','spann','ivf','fusion','rummy']
colors=['#315d99','#007865']
names=dict(zip(order,['BANG','SPANN','IVF–RaBitQ','FusionANNS stop','RUMMY-style']))
def table(name):
    with (E/'analysis'/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def save(fig,name):
    for fmt in ['png','pdf']:fig.savefig(E/'figures'/(name+'.'+fmt),facecolor='white',dpi=144)
    plt.close(fig)
def title(fig,title,sub,legend=True):
    fig.text(.036,.925,title,weight='bold',size=20.5)
    fig.text(.036,.867,sub,color='#45566e',size=12.6)
    if legend:
        handles=[Line2D([],[],c=c,marker='os'[i],ms=6,lw=2.1,label=l) for i,(c,l) in enumerate(zip(colors,['L0   Query-private reads','L1   Within-batch sharing']))]
        fig.legend(handles=handles,ncol=2,loc='upper left',bbox_to_anchor=(.026,.842),frameon=False,fontsize=11.5)
def compare():
    best={(r['method'],r['level']):r for r in table('best')}
    fig,axs=plt.subplots(1,3,figsize=(14.4,7.15))
    title(fig,'LAION 30M    /    What changes when queries share pages?',
          'Modeled H200 + SG3 HBF    ·    7 GiB    ·    Recall@10 ≥ 95%    ·    Mean ≤ 10 ms    ·    One batch in flight, no pipeline')
    fig.subplots_adjust(left=.207,right=.967,wspace=.225,bottom=.158,top=.68)
    rs=[best[m,l] for m in order for l in ('L0','L1')]
    ys=[i+off for i in range(5) for off in (-.165,.165)]
    for j,(ax,f,ttl) in enumerate(zip(axs,['qps','useful_GBs','any_pct'],['Throughput  ·  QPS','Useful GB/s  ·  log scale','HBF sending data  ·  % of time'])):
        ax.set_title(ttl,loc='left',size=12.5,pad=14,weight='bold')
        ax.set_ylim(4.49,-.51)
        for y in np.arange(.5,4):ax.axhline(y,color='#dae2ea',lw=.78)
        ax.set_yticks(ys)
        if j==0:
            ax.set_yticklabels([f"{names[r['method']]}     B{r['B']}"+('*' if float(r['full_mean_ms'])>10 else '') for r in rs],fontsize=10.4)
            for i,t in enumerate(ax.get_yticklabels()):t.set_color(colors[i%2])
            ax.set_xlim(0,49600);ax.set_xticks(range(0,45000,10000))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x/1000:g}k' if x else '0'))
        else:
            ax.set_yticklabels([])
            if j==1:
                ax.set_xscale('log');ax.set_xlim(.58,6600);ax.set_xticks([1,10,100,1000],['1','10','100','1,000']);ax.xaxis.set_minor_locator(NullLocator())
            else:ax.set_xlim(0,55);ax.set_xticks(range(0,51,10))
        ax.grid(axis='x',color='#e2e8ef',lw=.82);ax.set_axisbelow(True);ax.tick_params(axis='y',length=0,pad=10)
        for i,(r,y) in enumerate(zip(rs,ys)):
            v=float(r[f]);c=colors[i%2]
            ax.hlines(y,.58 if j==1 else 0,v,color=c,lw=2.7)
            ax.plot(v,y,'os'[i%2],color=c,ms=5.5)
            ax.annotate(f'{v:,.0f}' if not j else f'{v:.2f}',(v,y),xytext=(6,0),textcoords='offset points',va='center',color=c,weight='bold',size=10)
    fig.text(.036,.063,'* The final partial batch brings the mean below 10 ms. Bandwidth counts each scored vector ID once per batch.',color='#475b70',size=11)
    save(fig,'comparison')
def curves():
    fig,axs=plt.subplots(2,3,figsize=(14.3,8.05))
    title(fig,'Batch size and throughput under the 10 ms limit','LAION 30M    ·    Modeled H200 + SG3 HBF    ·    7 GiB    ·    Recall@10 ≥ 95%    ·    No application pipeline',False)
    fig.subplots_adjust(left=.081,right=.96,wspace=.29,hspace=.52,top=.766,bottom=.141)
    rows=table('grid')
    for m,ax in zip(order,axs.ravel()):
        ax.set_title(names[m],weight='bold',loc='left',size=13,pad=9)
        for j,l in enumerate(['L0','L1']):
            r=[x for x in rows if x['method']==m and x['level']==l and x['status']!='vram']
            b=np.array([int(x['B']) for x in r]);q=np.array([float(x['qps'])/1e3 for x in r])
            ok=np.array([x['status']=='pass' for x in r]);c=colors[j]
            ax.plot(b,q,color=c,ls=['-','--'][j],lw=1.65)
            for valid in [False,True]:
                mask=ok==valid
                ax.plot(b[mask],q[mask],marker='os'[j],ls='none',ms=5.3 if not j else 4.4,mfc=c if valid else 'white',mec=c,mew=1.1)
        ax.set_xscale('log',base=2);ax.set_ylim(bottom=0)
        ticks=[k for k in [1,4,16,64,256,1024] if k<=max(b)]
        ax.set_xticks(ticks,list(map(str,ticks)));ax.grid(color='#e1e7ef',lw=.8);ax.set_axisbelow(True)
        ax.tick_params(labelsize=10)
    ax=axs[1,2];ax.axis('off')
    handles=[Line2D([],[],c=c,ls=['-','--'][j],marker='os'[j],ms=6,label=s) for j,(c,s) in enumerate(zip(colors,['L0   Query-private reads','L1   Within-batch sharing']))]
    handles.extend([Line2D([],[],c='#45566e',ls='none',marker='o',mfc=f,ms=6,label=s) for f,s in [('#45566e','Mean ≤ 10 ms'),('white','Mean > 10 ms')]])
    ax.legend(handles=handles,loc='upper left',frameon=False,labelspacing=.95,borderaxespad=0)
    ax.text(.025,.105,'Memory-infeasible points are omitted.\nThey remain in the full data table.',transform=ax.transAxes,color='#52647b',size=10.6)
    fig.text(.018,.48,'Thousand queries per second',rotation='vertical',va='center',size=12)
    fig.text(.5,.053,'Batch size  ·  log scale',ha='center',size=12)
    save(fig,'sweep')
compare()
curves()

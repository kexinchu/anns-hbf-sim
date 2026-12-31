"""Two static scientific figures, all values read from the tabular analysis."""
from analyze import *
sys.path.append(str(ROOT/'build/tier-frontier/plot-lib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator,StrMethodFormatter
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
  'axes.edgecolor':'#a1aab6','axes.labelcolor':'#283548','text.color':'#182539',
  'xtick.color':'#334254','ytick.color':'#334254','pdf.fonttype':42,'font.family':'DejaVu Sans'})
style={'spann':('#027866','o'),'ivf':('#245998','s'),'bang':('#b64b24','D'),'fusion':('#84458f','^'),'rummy':('#927114','v')}
src,dest=map(Path,sys.argv[1:])
dest.mkdir(parents=True,exist_ok=True)
def write(fig,name):
    for ext in ['png','pdf']:fig.savefig(dest/(name+'.'+ext),dpi=155,facecolor='white')
    plt.close(fig)
def curves():
    data=readcsv(src/'curve.csv')
    fig,axes=plt.subplots(1,2,figsize=(13.8,6.3),sharey=True,gridspec_kw={'width_ratios':[1,1.22]})
    fig.subplots_adjust(left=.078,right=.978,bottom=.205,top=.703,wspace=.105)
    fig.text(.078,.916,'LAION 30M   ·   Recall and throughput',size=23,weight='bold')
    fig.text(.078,.858,'RTX 4060 Laptop    /    7 GiB VRAM    /    batch 4    /    1 batch in flight    /    GPU FTL + simulated SG3    /    250.5 GB/s receiver',size=12,color='#445469')
    handles=[]
    for m,(col,mark) in style.items():
        xy=sorted([(100*float(r['recall']),float(r['qps']),int(r['estimated'])) for r in data if r['method']==m])
        front=[];best=0
        for x,y,e in reversed(xy):
            if not e and y>best:front.append((x,y));best=y
        handles.append(Line2D([],[],color=col,marker=mark,label=LABELS[m],lw=2.0,ms=6))
        for ax in axes:
            if front:ax.plot(*zip(*front),lw=2.15,c=col,zorder=2)
            for x,y,e in xy:
                if e:
                    ax.scatter(x,y,s=46,marker='x',c=col,linewidths=1.55,zorder=5)
                else:
                    on=(x,y) in front
                    ax.scatter(x,y,s=24 if on else 21,marker=mark,
                       facecolors=col if on else 'white',edgecolors=col,linewidths=.95,zorder=4,alpha=1 if on else .69)
    fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.071,.834),frameon=False,ncol=5,fontsize=11.2,columnspacing=2.1)
    for ax,ttl,lim,ticks in zip(axes,['All configurations','90–97% recall'],[(71,98.4),(90,97)],[[75,80,85,90,95,98],range(90,98)]):
        ax.set_title(ttl,loc='left',pad=11,fontsize=13.5,weight='normal')
        ax.set_yscale('log');ax.set_ylim(265,4000);ax.set_xlim(*lim);ax.set_xticks(ticks)
        ax.set_xlabel('Achieved Recall@10 (%)',labelpad=6)
        ax.set_yticks([300,500,750,1000,1500,2000,3000])
        ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        ax.yaxis.set_minor_locator(NullLocator());ax.grid(axis='y',color='#dbe1e9',lw=.9)
        ax.axvline(95,ls=(0,(1.3,2.2)),c='#758395',lw=1.25,zorder=0)
    axes[0].set_ylabel('End-to-end QPS  (log scale)')
    n=sum(int(r['segmented_gpu']) for r in data)
    assert len(data)==84 and n==9 and all(r['estimated']=='0' for r in data)
    fig.text(.078,.044,f'{len(data)} configurations. Filled markers trace the frontier. Hollow markers show other replays. The dotted line marks 95% recall.',size=10.4,color='#45566a')
    fig.text(.078,.010,'GPU stage timings and simulated storage. 9 settings use separately timed routing and scoring. No interpolation is used to select a configuration.',size=9.6,color='#536479')
    write(fig,'recall-qps')
def utilization():
    rows=readcsv(src/'all.csv')
    arms=[('B4','lists=35','B4 / W1   ·   4060'),('B4-fast-rx','lists=35','B4 / W1   ·   faster receiver'),
          ('B64','w1s1','B64 / W1   ·   1 slot'),('B64','w1s2','B64 / W1   ·   2 slots'),('B64','w2s2','B64 / W2   ·   2 slots')]
    fig=plt.figure(figsize=(12,5.05));ax=fig.add_axes([.275,.188,.42,.58])
    fig.text(.047,.897,'SPANN   ·   Time on the wire and useful bandwidth',fontsize=19,weight='bold')
    fig.text(.047,.824,'LAION 30M    /    7 GiB    /    Recall@10 ≥ 95%    /    read-only SG3    /    end-to-end time',fontsize=11,color='#445469')
    for x,txt in [(.047,'Configuration'),(.275,'Wire utilization'),(.817,'Useful GB/s'),(.955,'QPS')]:
        fig.text(x,.745,txt,fontsize=11,weight='bold',ha='right' if x>.7 else 'left')
    for i,(basis,c,label) in enumerate(arms):
        a,=[r for r in rows if r['basis']==basis and r['config']==c and r['estimated']=='0']
        y=[4.0,3.08,1.71,.79,-.13][i];v=float(a['any_pct']);u=float(a['channel_pct'])
        ax.barh(y,100,height=.45,color='#eff2f6')
        ax.barh(y,v,height=.45,color='#7cc7bd')
        ax.barh(y,u,height=.45,color='#096b61')
        ax.text(v+1.6,y,f'{v:.1f}%',va='center',fontsize=11.5,weight='bold')
        for x,s,ha in [(-54.3,label,'left'),(129.1,format(float(a['useful_GBs']),',.1f'),'right'),(161.9,format(float(a['qps']),',.0f'),'right')]:
            ax.text(x,y,s,ha=ha,va='center',clip_on=False,fontsize=11.6)
    ax.set_xlim(0,100);ax.set_ylim(-.68,4.85);ax.axis('off')
    ax.plot([-54.3,161.9],[2.41,2.41],lw=.8,color='#c9d5db',clip_on=False)
    fig.text(.047,.105,'Dark teal shows average channel occupancy. Total colored length shows time with at least one active channel.',color='#384961',size=10.3)
    fig.text(.047,.048,'B4 uses the screenshot index. B64 uses the E039 SPANN layout and a modeled target GPU. The two rows within B4 change only the receiver.',color='#526276',size=9.6)
    write(fig,'spann-time')
curves();utilization()

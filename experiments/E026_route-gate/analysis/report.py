"""Derive ordinary, zero and mixed cohorts. Group totals always use page unions."""
from pathlib import Path
import csv,json,sys
import numpy as np
out=Path(__file__).resolve().parent
e=out.parent
def load(rid,name):
    d=e/'results'/rid
    assert json.loads((d/'run.json').read_text())['status']=='completed'
    with (d/'raw'/name).open() as f:return list(csv.DictReader(f))
def save(p,rows):
    with (out/p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
r=load('route-001','summary.csv')
b={v['cohort']:v for v in r if v['mode']=='base'}
items=[]
for v in r+load('tighten-001','summary.csv'):
    cohort=v['cohort'];a=b[cohort];n=int(a['queries']);p=int(a['pages'])
    tight='saved_pages' in v
    batches=int(v['batches' if tight else 'active_batches'])
    affected=int(v['triggered'])
    saved=int(v['saved_pages']) if tight else p-int(v['pages'])
    refs=int(v['records']) if tight else int(a['records'])-int(v['records'])
    drops=int(v['whole' if tight else 'dropped_lists'])
    items.append(dict(mode=v['mode'],cut=v.get('cut','improvement'),cohort=cohort,queries=n,
        triggered=affected,bypass_pct=100*(1-affected/n),batches_with_work=batches,
        original_pages=p,saved_pages=saved,saved_pct=100*saved/p,saved_q=saved/n,
        saved_records=refs,dropped_lists=drops))
save('gates.csv',items)
allg={(v['mode'],v['cut']):v for v in items if v['cohort']=='ordinary'}
for m in ['list','radial','pca','nearest','active35']:
    choices=[v for v in allg.values() if v['mode']==m and v['bypass_pct']>=90]
    x=max(choices,key=lambda v:v['saved_pct'])
    print(m,x['cut'],x['bypass_pct'],x['saved_q'],x['saved_pct'])
ceil=[r for r in load('oracle-002','ceiling.csv') if r['pass_id']=='both' and r['cohort']=='ordinary']
assert [r['threshold'] for r in ceil]==['seed','first','final']
assert all(int(x['pages'])==int(b['ordinary']['pages']) for x in ceil)
prefix=[r for r in load('oracle-001','summary.csv') if r['pass_id']=='both' and r['cohort']=='ordinary']
save('thresholds.csv',ceil)
save('prefix.csv',prefix)
z=np.load(e/'results/route-001/raw/decisions.npz');tight=np.load(e/'results/tighten-001/raw/tight.npz')
assert np.array_equal(z['tau'],tight['tau'])
for v in items:
    x=v['mode']
    if x not in ('nearest','active35'):continue
    q=tight['tau']
    inside={'all':q>=0,'ordinary':q>0,'zero':q==0}[v['cohort']]
    k=(tight['upper'][int(x=='active35')]<q)&inside
    assert k.sum()==v['triggered'] and k.reshape(32,64).any(1).sum()==v['batches_with_work']
if '--tables' in sys.argv:sys.exit()
sys.path.append('build/tier-frontier/plot-lib')
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
for w in ('Regular','Bold'):fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-'+w+'.ttc')
ink,gray,teal,orange,navy,light='#142F44','#516878','#007B70','#B75320','#366286','#DEEAEE'
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10.7,'axes.unicode_minus':False,'text.color':ink,'axes.edgecolor':light,'ytick.color':gray,'xtick.color':gray,'pdf.fonttype':3})
fig=plt.figure(figsize=(12.6,6.3))
fig.text(.05,.896,'路由阈值能筛出少量查询，但这些查询分散在几乎所有批次',weight='bold',fontsize=18)
fig.text(.051,.827,'LAION 30M   /   SPANN p35   /   每遍 1,022 条普通记录   /   保留 B64 原批次   /   两遍 CPU 轨迹复算',fontsize=11.4,color=gray)
a=fig.add_axes([.085,.30,.365,.39]);bax=fig.add_axes([.583,.30,.365,.39])
for ax in [a,bax]:
    ax.set_axisbelow(True);ax.grid(axis='y',lw=.75,color=light)
    for k in ['left','right','top']:ax.spines[k].set_visible(False)
    ax.tick_params(length=0,pad=7)
a.set_title('A   第十名平方距离 ≤ 0.2 时触发',loc='left',pad=18,weight='bold',fontsize=12.8)
v=allg['radial','0.2'];vals=[100-v['bypass_pct'],v['batches_with_work']/32*100]
a.bar([0,1],vals,color=[teal,orange],width=.52)
a.set(ylim=(0,113),xlim=(-.6,1.6),xticks=[0,1],xticklabels=['触发的普通查询','至少一次触发的批次'],yticks=range(0,101,25))
a.yaxis.set_major_formatter('{x:.0f}%')
for i,(f,count) in enumerate(zip(vals,['100 / 2,044','30 / 32'])):a.text(i,f+3,f'{f:.2f}%  ({count})',ha='center',weight='bold')
bax.set_title('B   完美知道列表最小距离时的省页率',loc='left',pad=18,weight='bold',fontsize=12.8)
y=[float(x['saved_pct']) for x in ceil]
bax.bar(range(3),y,width=.6,color=[teal,navy,navy]);bax.set(xticks=range(3),xticklabels=['路由阈值','首段后阈值','最终阈值'],ylim=(0,72),yticks=range(0,71,20))
bax.yaxis.set_major_formatter('{x:.0f}%')
for i,p in enumerate(y):bax.text(i,p+1.8,f'{p:.3f}%' if i==0 else f'{p:.2f}%',ha='center',weight='bold')
fig.text(.051,.135,'A   每条查询只需比较一次。若 GPU 对整个批次启动额外判断，只有 2 批能完全跳过。',color=gray,fontsize=10.5)
fig.text(.051,.074,'B   离线诊断，要求保留所有阈值内的引用。后两项假设发页前就知道未来阈值，不能当作实际收益。',color=gray,fontsize=10.5)
for ext in ('pdf','png'):fig.savefig(e/'figures'/('route.'+ext),dpi=165)

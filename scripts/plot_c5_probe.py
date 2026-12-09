"""Descriptive held-out curves only; no parameter fitting."""
import pathlib,json,sys,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=pathlib.Path(sys.argv[1]);rows=json.loads((r/'audit.json').read_text())['groups']
with (r/'curves.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
fig,axes=plt.subplots(3,3,figsize=(13,10),sharex=True)
for wi,w in enumerate([1,4,8]):
 for ni,n in enumerate([128,2048,65536]):
  ax=axes[wi,ni]
  for pol in ['ca','cg']:
   xx=[1,2,4,8,16];yy=[]
   for i in xx:
    group=[v for v in rows if v['kind']=='outstanding' and v['warps']==w and v['nodes']==n and v['ilp']==i and v['policy']==pol]
    yy.append(np.median([v['pass1_median_ns']/v['logical_warp_load_instructions_per_pass'] for v in group]))
   ax.plot(xx,yy,'o-',label=pol)
  ax.set_title(f'{w} warps, {n*128/1024:g} KiB');ax.set_xscale('log',base=2);ax.set_xticks(xx,xx);ax.grid(alpha=.2)
  if wi==2:ax.set_xlabel('Independent chains/lane')
  if ni==0:ax.set_ylabel('ns / logical warp load (amortized)')
  ax.legend()
fig.suptitle('Blind ILP curves: not physical request capacity');fig.tight_layout();fig.savefig(r/'ilp-curves.png',dpi=160);plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(14,4))
for ax,sh in zip(axes,[0,32768,66048]):
 for pol in ['ca','cg']:
  groups=[v for v in rows if v['kind']=='contention' and v['shared']==sh and v['policy']==pol];xx=sorted({v['blocks'] for v in groups})
  ax.plot(xx,[np.median([v['pass1_median_ns'] for v in groups if v['blocks']==x])/1000 for x in xx],'o-',label=pol)
 ax.set_ylim(0,260);ax.set_title(f'Dynamic shared {sh} B/CTA');ax.set_xlabel('Grid CTAs');ax.set_ylabel('Median CTA first-pass us');ax.legend();ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(r/'cta-curves.png',dpi=160);plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4));xs=[0,128,512,2048,65536]
for pol in ['ca','cg']:
 for phase in [1,2]:
  ys=[np.median([v[f'pass{phase}_median_ns'] for v in rows if v['kind']=='interference' and v['policy']==pol and v['noise']==n])/1000 for n in xs]
  ax.plot(range(5),ys,'o-' if phase==2 else 'x--',label=f'{pol}, pass {phase}')
ax.set_xticks(range(5),['0','16 KiB','64 KiB','256 KiB','8 MiB']);ax.set_xlabel('Interference region');ax.set_ylabel('Target pass us (256 iterations)');ax.legend();ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(r/'interference-curves.png',dpi=160)

from pathlib import Path
import csv, os
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/hbf-strict-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

p=Path(__file__).resolve().parent
rows=list(csv.DictReader((p/'summary.csv').open()))
fig,axes=plt.subplots(1,3,figsize=(13.5,3.7),layout='constrained')
for profile,label in [('fast_full','Fast path, full page'),('fast_useful','Fast path, useful bytes'),('slow_egress_full','7 GB/s egress + 8 us')]:
 r=[x for x in rows if x['workload']=='synthetic252' and x['profile']==profile]
 axes[0].plot([int(x['batch']) for x in r],[float(x['median_service_us']) for x in r],'-o',label=label)
axes[0].set(xscale='log',yscale='log',xlabel='Cold batch size',ylabel='Batch completion (us)',title='Path changes bottleneck')
axes[0].legend(fontsize=8)
for wn,label in [('synthetic252','Uniform synthetic'),('yfcc_bin3','YFCC, selectivity >10%')]:
 r=[x for x in rows if x['workload']==wn and x['profile']=='fast_full']
 axes[1].plot([int(x['batch']) for x in r],[100*(float(x['median_gap_to_lb'])-1) for x in r],'-o',label=label)
axes[1].set(xscale='log',xlabel='Cold batch size',ylabel='Median gap above lower bound (%)',title='Fixed-task scheduling headroom')
axes[1].legend(fontsize=8)
sweep=list(csv.DictReader((p/'sensitivity.csv').open()))
for bw,label in [(24000.,'24 GB/s per channel'),(500.,'0.5 GB/s per channel')]:
 r=[x for x in sweep if int(x['banks'])==256 and float(x['tr_us'])==20 and int(x['batch'])==8 and int(x['slots'])==2 and float(x['channel_bw_bytes_us'])==bw]
 axes[2].plot([int(x['outstanding_per_channel']) for x in r],[float(x['service_us']) for x in r],'-o',label=label)
axes[2].set(xscale='log',yscale='log',xlabel='Outstanding cap per channel',ylabel='Batch completion (us)',title='Concurrency matters on both paths')
axes[2].legend(fontsize=8)
fig.suptitle('Analytical resource model replay; not hardware or online serving measurements',fontsize=11)
fig.savefig(p/'mechanism_screen.png',dpi=180)
fig.savefig(p/'mechanism_screen.pdf')

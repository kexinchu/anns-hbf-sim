"""Fluid approximation for picking candidates only. Not performance evidence."""
import csv
from pathlib import Path
for route in ('fp32','gemm'):
 fees=list(csv.DictReader(open(f'experiments/E039_gpu-ftl-sg3/results/order-clock-001/raw/list_{route}/fees.csv')))
 def simulate(cut,tax=2):
  loop,releases=[0.,0.],[0.,0.]
  now=0; wait=0; loss_sum=0; pub=[0]*16
  gap=0
  for k in range(16):
   x,y=fees[k*2:k*2+2]
   a=lambda i:float(x[i+'_ticks'])/3e6
   b=lambda i:float(y[i+'_ticks'])/3e6
   f=cut/524288
   n=cut+int(y['pages'])+524288-cut
   if not k:now=a('front');pub[0]=now
   if k!=15:
    now+=float(fees[k*2+2]['front_ticks'])/3e6;pub[k+1]=now
   start=max(pub[k],releases[0])+a('publish')*f
   mid=start+cut/600
   sec=max(mid,releases[1]+b('publish'))
   t_end=sec+(n-cut)/600
   loss=1-a('free')/a('busy')
   for j,ready in enumerate((mid+26,t_end+6)):
    wait+=max(0,ready-now)
    now=max(now,ready)+tax+(f*a('pre') if j==0 else b('pre')+(1-f)*a('pre'))
    end=now+(f*a('free') if j==0 else b('free')+(1-f)*a('free'))
    dur=min(max(0,t_end-now),(end-now)/(1-loss*.82))
    if j:dur=0
    over=loss*.82*dur
    if j==0 and k!=15:
      releases[0]=end+over
      gap+=max(0,end+over-t_end)
    if j==1 and k!=15:
      start2=max(pub[k+1],releases[0])+a('publish')*f
      dur=max(0,end-max(now,start2))/(1-loss*.82)
      over=dur*.82*loss
    now=end+over
    if j:now+=b('post')
    releases[j]=now
    loss_sum+=over
  return int(1024e6/now),round(wait/16),round(loss_sum/16),round(gap/16)
 for cut in range(262144,524289,16384):
   print(route,cut,simulate(cut,0 if cut==524288 else 2))

"""python3 read_trace.py paths.bin --query 0 > query0.json"""
import argparse,json,numpy as np
p=argparse.ArgumentParser();p.add_argument('path');p.add_argument('--query',type=int,required=True);args=p.parse_args()
a=np.memmap(args.path,dtype='<u4',mode='r');pos=0
while pos<len(a):
 qi,nw=map(int,a[pos:pos+2]);pos+=2;waves=[]
 for r in range(nw):
  n,m=map(int,a[pos:pos+2]);pos+=2
  if qi==args.query:waves.append({'round':r,'pages_unordered':a[pos:pos+n].tolist(),'parents_score_ordered':a[pos+n:pos+n+m].tolist()})
  pos+=n+m
 if qi==args.query:print(json.dumps({'query':qi,'waves':waves}));break
else:raise SystemExit('query not found')

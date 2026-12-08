import numpy as np,json
from pathlib import Path
src=Path('/dev/shm/hbf-page-paths-10k-v21-20261207');root=Path('/home/kec23008/hbf-blockgraph-2026-11-24');g=np.memmap(root/'graph.u32','<u4',mode='r',shape=(10000000,64));inv=np.memmap(root/'inverse.u32','<u4',mode='r');raw=np.memmap(src/'paths.bin','<u4',mode='r');a=np.load('features.npy',mmap_mode='r');out=np.zeros((len(a),3),np.float32);out[:,2]=65;keys=a[:,0].astype(np.int64)*32+a[:,1].astype(np.int64);pos=0
while pos<len(raw):
 qi,nw=map(int,raw[pos:pos+2]);pos+=2
 for r in range(nw):
  n,m=map(int,raw[pos:pos+2]);pos+=2+n;pa=raw[pos:pos+m];pos+=m
  if qi>=10000 or not m:continue
  lo,hi=np.searchsorted(keys,[qi*32+r,qi*32+r+1]);ids=a[lo:hi,3].astype(np.uint32)
  if not len(ids):continue
  adj=np.asarray(g[pa]).ravel();u,first,c=np.unique(adj,return_index=True,return_counts=True);ix=np.searchsorted(u,ids);ok=(ix<len(u));ok[ok]&=u[ix[ok]]==ids[ok];out[lo:hi,0][ok]=c[ix[ok]];out[lo:hi,2][ok]=first[ix[ok]]//64+1
  pu,pc=np.unique(inv[adj]//3,return_counts=True);pi=np.searchsorted(pu,inv[ids]//3);out[lo:hi,1]=pc[pi]
np.save('graph_incoming.npy',out);print('DONE',out.shape,flush=True)

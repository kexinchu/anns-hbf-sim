import socket,json,time
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
import numpy as np
P=Path(__file__).resolve().parent;N=10_000_000;order=np.fromfile(P/'order.u32',dtype='u4');inv=np.fromfile(P/'inverse.u32',dtype='u4');assert np.array_equal(inv[order],np.arange(N,dtype='u4'))
bf=np.memmap('/dev/shm/hbf_block10m.bf16',dtype='u2',mode='r',shape=(N,200));graph=np.memmap(P/'graph.u32',dtype='u4',mode='r',shape=(N,64))
pages=np.memmap('/dev/shm/hbf_block10m.pages',dtype='u1',mode='w+',shape=(156250,11*4096));cent=np.empty((156250,208),'u2');cent[:,200:]=0
for lo in range(0,156250,1000):
 hi=min(lo+1000,156250);ii=order[lo*64:hi*64];xx=bf[ii].reshape(hi-lo,64,200);v=np.zeros((hi-lo,64,208),'u2');v[:,:,:200]=xx;pages[lo:hi,:7*4096]=0;pages[lo:hi,:64*208*2]=v.reshape(hi-lo,-1).view('u1');pages[lo:hi,7*4096:]=graph[ii].reshape(hi-lo,-1).view('u1')
 f=(xx.astype('u4')<<16).view('f4').mean(axis=1);bits=f.view('u4');cent[lo:hi,:200]=((bits+0x7fff+((bits>>16)&1))>>16).astype('u2')
 if lo%10000==0:print('PACK',lo,flush=True)
pages.flush();np.save(P/'centroids.bf16.npy',cent);(P/'layout_complete.json').write_text(json.dumps(dict(blocks=156250,block_vectors=64,vector_dim=200,padded_dim=208,vector_pages=7,adjacency_pages=4,block_bytes=45056,total_bytes=156250*45056,layout='Greedy unassigned graph-neighbor BFS, no replication, all original graph edges retained; BF16 vectors+FP32 accumulation; block IDs obtained by inverse permutation',backing='/dev/shm/hbf_block10m.pages')));print('PACK COMPLETE',flush=True)

"""Structural IVF radial and recursive variance-axis balanced partition layouts."""
import socket
assert socket.gethostname().startswith(('cloudsys','kexin-server'))
from pathlib import Path
import argparse,json,time
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--base',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--vectors-per-page',type=int,default=10);a=p.parse_args();capacity=a.vectors_per_page
labels=np.load(a.data/'base_labels.npy');centers=np.load(a.data/'centroids.npy');n=len(labels)
x=np.array(np.memmap(a.base,dtype='<f4',mode='r',offset=8,shape=(n,centers.shape[1])),copy=True)
a.output.mkdir(exist_ok=True,parents=True)
radial=np.empty(n,dtype=np.float32)
for lo in range(0,n,100000):radial[lo:lo+100000]=np.square(x[lo:lo+100000]-centers[labels[lo:lo+100000]]).sum(1)
def save(name,order):
 assert len(order)==n and np.array_equal(np.sort(order),np.arange(n))
 page=np.empty(n,dtype=np.int32);page[order]=np.arange(n)//capacity
 np.save(a.output/(name+'.npy'),page)
save('ivf_radial',np.lexsort((radial,labels)))
ordered=np.argsort(labels,kind='stable');ends=np.r_[0,np.flatnonzero(labels[ordered][1:]!=labels[ordered][:-1])+1,n];chunks=[]
def partition(ids):
 if len(ids)<=capacity:return ids
 axis=np.var(x[ids],axis=0).argmax();middle=max(capacity,(len(ids)//(2*capacity))*capacity)
 pos=np.argpartition(x[ids,axis],middle);ids=ids[pos]
 return np.concatenate((partition(ids[:middle]),partition(ids[middle:])))
for i,(lo,hi) in enumerate(zip(ends[:-1],ends[1:])):
 chunks.append(partition(ordered[lo:hi]))
 if i%512==0:print('lists',i,flush=True)
save('ivf_recursive_geometry',np.concatenate(chunks))
print('complete',flush=True)

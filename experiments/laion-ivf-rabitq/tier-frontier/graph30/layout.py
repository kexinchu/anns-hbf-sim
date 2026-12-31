import argparse
import ast
from pathlib import Path
import os
import struct
import subprocess

import numpy as np

OUT = Path('build/tier30/graph')
RAW = Path('build/laion-ivf/scale/data/30m.f16')

def verify_reorder(folder,raw,mapping):
    # RAFT writes '<e2' in its NumPy half header. NumPy calls the same
    # IEEE binary16 representation '<f2'. Validate the header before mapping.
    p=folder/'reordered_dataset.npy'
    with p.open('rb') as f:
        assert f.read(8)==b'\x93NUMPY\x01\x00'
        header=ast.literal_eval(f.read(struct.unpack('<H',f.read(2))[0]).decode().strip())
        offset=f.tell()
    assert header['descr'] in ('<e2','<f2') and tuple(header['shape'])==(len(mapping),512)
    assert not header['fortran_order'] and p.stat().st_size==offset+len(mapping)*1024
    x=np.memmap(p,'f2','r',offset=offset,shape=(len(mapping),512))
    rows=np.random.default_rng(8002).choice(len(mapping),4096,replace=False)
    np.testing.assert_array_equal(x[rows],raw[mapping[rows]])

def verify_pages(path,raw,graph,mapping,repairs):
    n=len(mapping)
    pages=np.memmap(path,'u1','r',shape=((n+2)//3,4096))
    assert path.stat().st_size==pages.nbytes
    edits={}
    for src,slot,tgt in np.fromfile(repairs,dtype='u4').reshape(-1,3):
        edits.setdefault(int(src),{})[int(slot)]=int(tgt)
    selected=np.random.default_rng(778).choice(n,min(8192,n),replace=False)
    for vertex in selected:
        idx=int(mapping[vertex])
        offset=(idx%3)*1284
        b=pages[idx//3,offset:offset+1284]
        if not np.array_equal(b[:1024].view('f2'),raw[idx]):
            raise ValueError(f'vector mismatch in physical node {idx}')
        row=graph[vertex].copy()
        for slot,tgt in edits.get(vertex,{}).items():
            row[slot]=tgt
        expected=np.unique(mapping[row])
        expected=expected[expected!=idx]
        meta=b[1024:].view('u4')
        if len(expected)!=meta[0] or not np.array_equal(meta[1:1+len(expected)],expected):
            raise ValueError(f'neighbor mismatch in physical node {idx}')
    print('verified physical nodes',len(selected),'file_bytes',pages.nbytes,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dir',type=Path,default=OUT)
    args=p.parse_args()
    folder=args.dir/'ace'
    graph=np.load(folder/'cagra_graph.npy',mmap_mode='r')
    mapping=np.load(folder/'dataset_mapping.npy',mmap_mode='r')
    n=len(mapping)
    assert graph.shape==(n,64) and mapping.ndim==1 and graph.dtype==mapping.dtype==np.uint32
    raw=np.memmap(RAW,dtype='f2',mode='r',shape=(n,512))
    verify_reorder(folder,raw,mapping)
    # Fixed data-only medoid approximation. The stride samples the whole
    # corpus; queries and their labels play no role in startup or routing.
    stride=max(1,n//131072)
    sample=np.asarray(raw[::stride],dtype='f4')
    delta=sample - sample.mean(0,dtype='f8').astype('f4')
    entry=int(np.einsum('ij,ij->i',delta,delta).argmin())*stride
    search=np.flatnonzero(mapping==entry)
    assert len(search)==1
    repairs=args.dir/'repairs.bin'
    subprocess.run([OUT/'reach',folder/'cagra_graph.npy',str(n),str(search[0]),repairs],check=True)
    partial=args.dir/'graph.f16.tmp'
    subprocess.run([OUT/'pack',str(n),RAW,folder/'cagra_graph.npy',folder/'dataset_mapping.npy',repairs,partial],check=True)
    verify_pages(partial,raw,graph,mapping,repairs)
    os.replace(partial,args.dir/'graph.f16.pages')
    (args.dir/'laion_disk_metadata.bin').write_bytes(struct.pack('<QQIIII',entry,2308,2,512,64,n))
    print('layout ready',n,'seed',entry,flush=True)

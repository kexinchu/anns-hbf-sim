"""Select only dynamic memberships that were not already scored in CUDA calibration."""
import csv
from pathlib import Path
import numpy as np

def differences(out,rows,perms,original,cal,ref_dir):
    sizes={int(r['b']):int(r['grain_mib']) for r in csv.DictReader((perms/'grid.csv').open())}
    cases=np.load(cal/'answers.npz')['cases']
    measured={(B,i,m) for B,b,rep,lo,i,m,ns,hits in cases}
    selected=set()
    with (out/'membership.csv').open('x') as f:
        w=csv.writer(f)
        w.writerow('B rep lo row grain_mib pages reassigned records_changed rescored'.split())
        for (B,rep,lo),r in rows.items():
            i=r['i'];m=sizes[B];n=r['n']
            assert (B,i,m) in measured
            rank=np.arange(n,dtype='i4')//(256*m)
            p=np.fromfile(original/f'{B}_{i}.i32','i4')
            q=np.fromfile(perms/f'{B}_{i}.i32','i4')
            a=np.full(n,-1,'i4');b=a.copy();a[p]=rank;b[q]=rank
            assert len(p)==len(q)==n and a.min()>=0 and b.min()>=0
            changes=int((a!=b).sum())
            refs=np.fromfile(ref_dir/f'{B}_{i}.i32','i4')
            if changes or not lo:selected.add((B,rep,lo))
            w.writerow([B,rep,lo,i,m,n,changes,int(refs[a!=b].sum()),int(changes>0 or not lo)])
    print('rechecking',len(selected),'changed batches and anchors out of',len(rows),flush=True)
    return sizes,selected

def prepare_both(gpu,base,ranks,active):
    # One archived FP16 read per posting list for the union of the two passes.
    import os
    gpu.images={};gpu.loaded=None
    off=gpu.s.offsets
    plans=[]
    for lo in range(base,base+64,8):
        ix=np.r_[lo:lo+8,lo+1024:lo+1032]
        keys=np.unique(ranks[ix][active[ix]])
        lens=off[keys+1]-off[keys]
        dest=np.cumsum(np.r_[0,lens],dtype='i4')
        assert int(dest[-1])*4096<=len(gpu.device)
        for h,l in zip(keys,lens):
            os.posix_fadvise(gpu.fd,int(off[h])*4096,int(l)*4096,os.POSIX_FADV_WILLNEED)
        plans.append((lo,keys,lens,dest))
    for lo,keys,lens,dest in plans:
        host=np.empty(int(dest[-1])*4096,'u1')
        for h,l,k in zip(keys,lens,dest):
            n=int(l)*4096;a=int(k)*4096
            assert os.preadv(gpu.fd,[host[a:a+n]],int(off[h])*4096)==n
        gpu.images[lo]=(keys,dest,host)

"""Refine page locality in the same 16-D space as the frozen candidate generator."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import layouts


def refine(base, leaf_sizes=(16,32,64,128)):
    coords=base.reshape(-1,16,8).sum(2).astype(np.float32)
    tree=layouts.tree_order(coords,"pca")
    rank=np.empty_like(tree)
    rank[tree]=np.arange(len(tree))
    x=torch.from_numpy(coords).cuda()
    x2=(x*x).sum(dim=1,keepdim=True)
    for size in leaf_sizes:
        order=tree.copy()
        centers=torch.from_numpy(coords[order].reshape(-1,size,16).mean(1)).cuda()
        for _ in range(8):
            center2=centers.square().sum(1)
            labels=[]
            for i in range(0,len(x),1024):
                dist=x2[i:i+1024]+center2-2*(x[i:i+1024] @ centers.T)
                labels.append(dist.argmin(1).cpu().numpy())
            label=np.concatenate(labels)
            # CPU accumulation in fixed order makes center updates reproducible.
            count=np.bincount(label,minlength=len(centers))
            nz=count>0
            c=centers.cpu().numpy().copy()
            for d in range(16):
                sums=np.bincount(label,weights=coords[:,d],minlength=len(c))
                c[nz,d]=sums[nz]/count[nz]
            centers=torch.from_numpy(c).cuda()
        order=np.lexsort((rank,label)).astype(np.int32)
        yield f"lloyd{size}",order
        if size==32:
            # Pack exactly one page of 32 native uint8 records per center. Give
            # first choice to points with the largest cost of using an alternative.
            capacity=len(x)//len(centers)
            available=np.full(len(centers),capacity,np.int32)
            nearest,penalty=[],[]
            for i in range(0,len(x),1024):
                dist=x2[i:i+1024]+(centers*centers).sum(1)-2*(x[i:i+1024] @ centers.T)
                values,ids=dist.topk(64,largest=False,sorted=True)
                nearest.append(ids.cpu().numpy())
                penalty.append((values[:,1]-values[:,0]).cpu().numpy())
            nearest=np.concatenate(nearest)
            assigned=np.empty(len(x),np.int32)
            for v in np.argsort(-np.concatenate(penalty),kind="stable"):
                choices=nearest[v]
                free=np.flatnonzero(available[choices])
                if len(free):
                    chosen=choices[free[0]]
                else:
                    active=np.flatnonzero(available)
                    chosen=active[np.square(c[active]-coords[v]).sum(1).argmin()]
                assigned[v]=chosen
                available[chosen]-=1
            yield "capacity32",np.lexsort((rank,assigned)).astype(np.int32)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    a=p.parse_args()
    with np.load(a.work/"inputs.npz") as data:
        x,ids=data["base"],data["ids"]
    torch.set_float32_matmul_precision("highest")
    rec,kinds=layouts.records(x,"mixed")
    sizes=np.array([len(v) for v in rec])
    out=[]
    for method,order in refine(x):
        for fmt in ("u8","mixed"):
            if fmt=="u8":
                mapping, pages=layouts.pack(order,np.full(len(x),128),np.full(len(x),2))
            else:
                mapping,pages=layouts.pack(order,sizes,kinds)
            for striped in (False,True):
                key=f"{fmt}-{method}"+("-stripe" if striped else "")
                m=layouts.stripe(mapping,ids[1024:2048],pages) if striped else mapping
                np.save(a.work/(key+".npy"),m)
                blocks=layouts.page_ids(m)[ids[256:384]].reshape(4,-1)
                fills=[len(np.unique(b)) for b in blocks]
                out.append(dict(key=key,pages=pages,mean_fills=np.mean(fills)))
            print(key, fills,flush=True)
    (a.work/"clusters.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    main()

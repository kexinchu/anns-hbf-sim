"""Convert archived ACE visits into causal B4/W1 read rounds, preserving order."""
from pathlib import Path
import csv
import hashlib
import json
import mmap
import os
import sys
import numpy as np

E=Path("experiments/E055_recall-h200")
source=E/"results/cagra-002/raw"
stops=(2,4,6,8,10,12,16,20,24,32,48,64,96,128)
N=30_000_000
Q=1024
B=4
NB=Q//B

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def read_only(path,dtype,shape,offset=0):
    a=np.memmap(path,dtype,"r",offset=offset,shape=shape)
    a._mmap.madvise(mmap.MADV_RANDOM)
    return a

def gather(a,indices):
    """Bounded host read hints to avoid serial page faults during audit."""
    rows=np.asarray(indices,dtype=np.int64)
    output=np.empty((len(rows),a.shape[1]),a.dtype)
    with open(a.filename,"rb") as file:
        for i in range(0,len(rows),512):
            chunk=rows[i:i+512]
            for r in chunk:
                os.posix_fadvise(file.fileno(),a.offset+int(r)*a.strides[0],
                                 a.strides[0],os.POSIX_FADV_WILLNEED)
            output[i:i+len(chunk)]=a[chunk]
    return output

def distance(x,q):
    """Same no-FMA left-to-right accumulation in each lane as the C++ reference."""
    diff=(x.astype(np.float32)-q).reshape(*x.shape[:-1],64,8)
    part=np.zeros(diff.shape[:-2]+(8,),np.float32)
    for k in range(64):part+=diff[...,k,:]*diff[...,k,:]
    score=np.zeros(part.shape[:-1],np.float32)
    for k in range(8):score+=part[...,k]
    return score

def check_query(qi,refs,mapping,corpus,graph,q,answers):
    """Independently reconstruct a complete query from the actual saved graph."""
    records=[x[qi%B] for x in refs[qi//B]]
    all_nodes=np.concatenate(records[::2])
    issued=np.concatenate(records[1::2])
    adj=dict(zip(issued.tolist(),gather(graph,issued)))
    values=distance(gather(corpus,mapping[all_nodes]),q[qi])
    costs={int(v):(float(d),int(mapping[v])) for v,d in zip(all_nodes,values)}
    assert len(costs)==len(all_nodes) and len(adj)==len(issued)
    seen=set()
    expanded=set()
    beam=[]
    for t in range(len(answers)):
        new=records[2*t].tolist()
        if t:
            parents=[v for v in beam if v not in expanded][:2]
            assert parents==records[2*t-1].tolist()
            expanded.update(parents)
            expected=list(dict.fromkeys(int(v) for p in parents for v in adj[p] if v not in seen))
            assert expected==new
        assert not seen.intersection(new)
        seen.update(new)
        beam=sorted(beam+new,key=costs.get)[:256]
        assert [costs[v][1] for v in beam[:10]]==answers[t,qi].tolist()
    return dict(index=qi,parents=len(issued),scored=len(all_nodes),waves=len(answers))

def assemble(out):
    report=json.loads((source.parent/"run.json").read_text())
    assert report["status"]=="completed"
    for name in ["visits.bin","answers.bin","inputs.json","decisions","prefix.json"]:
        assert digest(source/name)==report["raw_sha256"][str(source/name)]
    gt=np.load("build/laion-ivf/scale/data/30m.gt.npy")[256:1280]
    assert gt.shape==(Q,10) and gt.min()>=0 and gt.max()<N
    assert np.all(np.diff(np.sort(gt,axis=1),axis=1)>0)
    # Each iteration contains 1024 ordered result arrays, each an (ID, d2) pair.
    answers=np.fromfile(source/"answers.bin","<u4").reshape(129,Q,10,2)
    ids=answers[:,:,:,0]
    d2=answers[:,:,:,1].view("<f4")
    assert np.isfinite(d2).all() and (d2>=0).all() and ids.max()<N
    assert np.all(np.diff(np.sort(ids,axis=2).astype('i8'),axis=2)>0)
    assert np.all(np.diff(d2,axis=2)>=0)
    assert np.all((np.diff(d2,axis=2)!=0)|(ids[:,:,1:]>ids[:,:,:-1]))
    # Stream format by iteration, then query: parent count, parent IDs, fresh
    # count, fresh IDs. Store every ID for audit. Initial seeds have no parent.
    trace=np.fromfile(source/"visits.bin","<u4")
    steps=257
    counts=np.zeros((NB,steps,B),np.int32)
    refs=[[[] for _ in range(steps)] for b in range(NB)]
    off=0
    for step in range(129):
        for qi in range(Q):
            for st in (step*2-1,step*2):
                n=int(trace[off]); v=trace[off+1:off+1+n];off+=1+n
                if st<0:
                    assert n==0
                    continue
                assert n<=(2 if st%2 else 128) and (st or n==128)
                counts[qi//B,st,qi%B]=n
                refs[qi//B][st].append(v)
    assert off==len(trace)
    grouped=counts.sum(axis=2,dtype=np.int32)
    pages=[]; requested=np.zeros((NB,steps),np.int32)
    unique=np.zeros((NB,steps),np.int32)
    for batch in range(NB):
        marks=np.concatenate([np.concatenate(group) for group in refs[batch]])
        assert marks.max()<N
        phase=np.repeat(np.arange(steps),grouped[batch])
        adjacency=phase%2==1
        # Dedup by the first appearance in each batch without looking ahead.
        all_pages=np.where(adjacency,7_500_000+marks//16,marks//4).astype("<u4")
        positions=np.sort(np.unique(all_pages,return_index=True)[1])
        pages.append(all_pages[positions])
        requested[batch]=np.bincount(phase[positions],minlength=steps)
        vec=np.flatnonzero(~adjacency)
        first=vec[np.unique(marks[vec],return_index=True)[1]]
        unique[batch]=np.bincount(phase[first],minlength=steps)
        assert requested[batch].sum()<=67072
    # Work for any cache-hit-only phase goes on the preceding read in this
    # batch. No later prefix contributes work to any earlier stopping point.
    table=[]
    for cap in stops:
        j=2*cap+1
        mask=requested[:,:j]>0
        active=np.flatnonzero(mask.ravel())
        assert mask[:,0].all()
        def fold(a):
            return np.add.reduceat(a.ravel(),active,dtype=np.int32)
        odd=np.arange(j)%2==1
        shape=counts[:,:j,:].max(axis=2)
        score_shape=np.where(odd,0,shape)
        parent_shape=np.where(odd,shape,0)
        vectors=fold(np.where(odd,0,grouped[:,:j]))
        parents=fold(np.where(odd,grouped[:,:j],0))
        offsets=np.r_[0,np.cumsum(requested[:,:j][mask],dtype="<i8")]
        batch=(active//j).astype("<i4")
        p=np.concatenate([pages[k][:requested[k,:j].sum()] for k in range(NB)])
        assert offsets[-1]==len(p) and (np.diff(offsets)>0).all()
        assert parents.sum()==grouped[:,1:j:2].sum()
        assert vectors.sum()==grouped[:,:j:2].sum()
        hits=(ids[cap,:,:,None]==gt[:,None,:]).any(2).sum(1)
        recall=float(hits.sum()/10240)
        stem=f"cagra_i{cap:03}"
        # ID permutation, per-query flags, page directory, full-batch frames,
        # 64 MiB fixed allowance for queries, candidate pools, kernels, metadata.
        shared=N*4
        private=2*B*N+9_375_000*4+int(requested[:,:j].sum(1).max())*4096+64*2**20
        np.savez(out/(stem+".npz"),method="cagra",config=f"ACE64,itopk256,width2,iters={cap}",
                 recall=recall,shared_bytes=shared,private_bytes=private,
                 cuts=offsets,pages=p,batch=batch,vectors=vectors,parents=parents,
                 answers=ids[cap],squared_l2=d2[cap],hits=hits,
                 useful_bytes=unique[:,:j].sum(1,dtype=np.int64)*1024,
                 iteration_cap=cap,stage=(active%j).astype(np.int32),
                 by_query=counts[:,:j],source_run="cagra-002",
                 score_shape=score_shape,parent_shape=parent_shape,
                 max_vectors=fold(score_shape),max_parents=fold(parent_shape))
        stats=dict(setting=stem,hits=int(hits.sum()),recall=recall,pages=len(p),
                   graph_pages=int((p>=7_500_000).sum()),rounds=len(batch),
                   scored=int(vectors.sum()),expanded=int(parents.sum()),
                   peak_vectors=int(vectors.max()),peak_parents=int(parents.max()),
                   peak_pages=int(np.diff(offsets).max()),mixed=int(((vectors>0)&(parents>0)).sum()),
                   shared_bytes=shared,private_bytes=private)
        table.append(stats)
        print(stats,flush=True)
    with (out/"sweep.csv").open("x") as f:
        writer=csv.DictWriter(f,table[0].keys());writer.writeheader();writer.writerows(table)
    # Verify the ACE permutation direction on a fixed sample, and every output
    # distance using the original (unpermuted) corpus and the eight-lane order.
    ace=Path("build/tier30/graph/ace")
    corpus=read_only("/data/laion-strict256/30m.f16","<f2",(N,512))
    reordered=read_only(ace/"reordered_dataset.npy","<f2",(N,512),128)
    mapping=np.load(ace/"dataset_mapping.npy",mmap_mode="r")
    take=np.random.default_rng(8002).choice(N,size=1024,replace=False)
    assert np.array_equal(gather(reordered,take),gather(corpus,mapping[take]))
    q=np.load("build/laion-ivf/graph-v1/query.npy")[:Q]
    chosen=ids[list(stops)]
    which,inverse=np.unique(chosen,return_inverse=True)
    raw=gather(corpus,which).astype("f4")
    positions=inverse.reshape(chosen.shape)
    for i,cap in enumerate(stops):
        score=distance(raw[positions[i]],q[:,None,:])
        assert np.array_equal(score,d2[cap]),cap
    graph=read_only(ace/"cagra_graph.npy","<u4",(N,64),128)
    trajectory=[check_query(i,refs,mapping,corpus,graph,q,ids) for i in [0,512,1023]]
    record=dict(checked_mapping=len(take),checked_distances=chosen.size,
                unique_answer_rows=len(which),gt_slice_sha256=hashlib.sha256(gt.tobytes()).hexdigest(),
                query_sha256=hashlib.sha256(q.tobytes()).hexdigest(),source_manifest=digest(source.parent/"run.json"),
                mapping_sha256=digest(ace/"dataset_mapping.npy"),trajectories=trajectory,
                config_sha256=digest(E/"configs/cagra.md"))
    (out/"checks.json").write_text(json.dumps(record,indent=2)+"\n")
    print(record,flush=True)
if __name__=="__main__":assemble(Path(sys.argv[1]))

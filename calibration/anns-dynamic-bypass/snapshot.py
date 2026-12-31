"""Fork one static DiskANN/SIFT1M graph after synthetic hub deletions; test on fresh query IDs."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import heapq
import json
from pathlib import Path
import struct

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source,'sha256').hexdigest()


def distance(query,vectors):
    diff=vectors-query
    return np.einsum('ij,ij->i',diff,diff)


def run(args):
    data=args.data
    meta=json.loads((args.geometry/'metadata.json').read_text())
    files=['sift_base.fvecs','sift_query.fvecs','sift_groundtruth.ivecs','index/sift']
    sig={s:digest(data/s) for s in files}
    assert all(sig[s]==meta['data_sha256'][s] for s in files)
    vectors=np.memmap(data/'sift_base.fvecs',mode='r',dtype='<f4').reshape(-1,129)[:,1:]
    query=np.memmap(data/'sift_query.fvecs',mode='r',dtype='<f4').reshape(-1,129)[:,1:]
    truth=np.memmap(data/'sift_groundtruth.ivecs',mode='r',dtype='<i4').reshape(-1,101)[:,1:]
    words=np.memmap(data/'index/sift',mode='r',dtype='<u4',offset=24)
    offsets=np.load(args.geometry/'graph-offsets.npy',mmap_mode='r')
    entry=meta['graph_start']
    assert len(vectors)==1_000_000 and len(query)==10_000
    @lru_cache(100000)
    def neighbors(v):
        off=int(offsets[v]); count=int(words[off])
        assert count<=32 and int(offsets[v+1])-off==count+1
        return tuple(map(int,words[off+1:off+1+count]))

    def search(q,ef,dead,overrides,skip):
        # Classic best-first with a size-ef list of nearest reached points; query-private
        # bypass deduplicates every extra adjacency read of a tombstoned row.
        d0=float(distance(q,vectors[[entry]])[0]); pool=[(-d0,-entry)]; queue=[(d0,entry)]
        visited={entry}; expanded=[]; bypassed=set()
        while queue:
            d,v=heapq.heappop(queue)
            if (d,v)>(-pool[0][0],-pool[0][1]) and len(pool)>=ef:
                break
            expanded.append(v)
            fresh=[]
            def consider(w):
                if w not in visited:
                    visited.add(w)
                    fresh.append(w)
            for x in overrides.get(v,neighbors(v)):
                if not skip or x not in dead:
                    consider(x)
                elif skip is True and x not in bypassed:
                    bypassed.add(x)
                    for w in neighbors(x):
                        if w not in dead:
                            consider(w)
            if not fresh:
                continue
            ds=distance(q,vectors[fresh])
            for x,dx in zip(fresh,ds):
                pair=(float(dx),x)
                if len(pool)<ef or pair<(-pool[0][0],-pool[0][1]):
                    heapq.heappush(queue,pair)
                    heapq.heappush(pool,(-pair[0],-x))
                    if len(pool)>ef: heapq.heappop(pool)
        ans=[-y for _,y in sorted(pool,reverse=True) if -y not in dead][:10]
        assert len(ans)==10
        return ans,len(visited),len(expanded)+len(bypassed),expanded

    rng=np.random.default_rng(20261212)
    select,train,test=np.split(rng.choice(len(query),size=64+128+256,replace=False),[64,192])
    ef_train=48
    popularity=Counter()
    for i in select:
        _,_,_,expanded=search(query[i],ef_train,set(),{},False)
        popularity.update(expanded)
    # Concentrate stress on 12 distinct busy routing vertices, separated by an edge.
    dead=set()
    for v,freq in sorted(popularity.items(),key=lambda e:(-e[1],e[0])):
        if v!=entry and not (dead&set(neighbors(v))) and all(v not in neighbors(w) for w in dead):
            dead.add(v)
        if len(dead)==12:
            break
    assert len(dead)==12
    parents=defaultdict(list)
    for i in train:
        _,_,_,expanded=search(query[i],ef_train,dead,{},True)
        for v in expanded:
            if dead.intersection(neighbors(v)):
                parents[v].append(int(i))

    options={}
    for v,how in parents.items():
        row=neighbors(v)
        # Spend exactly one existing slot per selected parent. Pick the first
        # tombstoned neighbor by stable ID and consider its outgoing live children.
        for t in sorted(dead.intersection(row)):
            possible=sorted(set(neighbors(t))-dead-set(row)-{v})
            if possible:break
        if not possible:continue
        db=vectors[possible]
        votes=Counter(possible[int(np.argmin(distance(query[i],db)))] for i in how)
        child=min(votes,key=lambda x:(-votes[x],x))
        geom=possible[int(np.argmin(distance(vectors[v],db)))]
        options[v]=(len(how),t,child,geom)
    hot=sorted(options,key=lambda v:(-options[v][0],v))
    assert len(options)>=32
    amount=32
    random=sorted(rng.choice(sorted(options),size=amount,replace=False).tolist())
    def repair(targets,method):
        output={}
        for v in targets:
            _,t,vote,geom=options[v]; chosen={'vote':vote,'geom':geom}[method]
            original=neighbors(v)
            patched=tuple(chosen if w==t else w for w in original)
            assert len(set(patched))==len(set(original))==len(original) and len(set(patched)-set(original))==1
            output[v]=patched
        return output
    policies={'traverse_tombstones':({},False),'drop_dead':({},'drop'),'private_bypass':({},True),
              'hot32_vote':(repair(hot[:amount],'vote'),True),
              'hot1_vote':(repair(hot[:1],'vote'),True),
              'hot32_geometry':(repair(hot[:amount],'geom'),True),
              'hot32_vote_drop_others':(repair(hot[:amount],'vote'),'drop'),
              'random32_vote':(repair(random,'vote'),True)}
    records={}; individual={}
    for ef in (32,48,64):
        result={}; metrics={}
        for tag,(ov,skip) in policies.items():
            rows=[]
            for i in test:
                ref=[int(w) for w in truth[i] if int(w) not in dead][:10]
                assert len(ref)==10
                ans,dots,adj,_=search(query[i],ef,dead,ov,skip)
                rows.append([len(set(ans)&set(ref)),dots,adj])
            metrics[tag]=np.array(rows)
            result[tag]=dict(recall10=float(np.mean(metrics[tag][:,0])/10),mean_L2=float(np.mean(metrics[tag][:,1])),
                mean_rows=float(np.mean(metrics[tag][:,2])),p95_L2=float(np.quantile(metrics[tag][:,1],.95)))
        for tag,vals in metrics.items():
            delta=vals-metrics['private_bypass']
            result[tag]['paired_vs_private']=dict(greater_hits=int(np.sum(delta[:,0]>0)),fewer_hits=int(np.sum(delta[:,0]<0)),
                equal_hits=int(np.sum(delta[:,0]==0)),fewer_L2=int(np.sum(delta[:,1]<0)),more_L2=int(np.sum(delta[:,1]>0)),
                equal_L2=int(np.sum(delta[:,1]==0)),same_hits_fewer_L2=int(np.sum((delta[:,0]==0)&(delta[:,1]<0))),
                same_hits_more_L2=int(np.sum((delta[:,0]==0)&(delta[:,1]>0))))
        records[ef]=result
        individual[ef]={tag:vals.tolist() for tag,vals in metrics.items()}
    examples={}
    raw=individual[48]
    changes=np.subtract(raw['hot32_vote'],raw['private_bypass'])
    for label,idx in [('most_L2_saved',np.argmin(changes[:,1])),('most_L2_added',np.argmax(changes[:,1]))]:
        examples[label]=dict(query_id=int(test[idx]),private=raw['private_bypass'][idx],
                             persistent=raw['hot32_vote'][idx])
    return dict(source_sig=sig,offsets_sha256=digest(args.geometry/'graph-offsets.npy'),seed=20261212,entry=entry,
        selected_deletions=sorted(dead),eligible_training_seen_parents=len(options),
        training_selected_edges=[(v,*options[v]) for v in hot[:amount]],random_parents=random,
        query_splits={'delete_selection':select.tolist(),'repair_training':train.tolist(),'held_out':test.tolist()},
        protocol="Synthetic one-off deletion of twelve separated hubs selected from the first 64 official queries. A disjoint 128-query split chooses the hottest live source rows and votes for a live second-hop child of their first viable deleted neighbor. Each of 32 persistent edits replaces exactly one tombstone reference without changing adjacency degree. Query-private bypass scans all live outgoing children of an encountered tombstone, once per tombstone per query; searchable tombstones are a separate baseline and cannot be returned. Classical best-first beam uses exact squared L2 and a stable ID tie breaker with ef 32/48/64; graphs are snapshot branches and the held-out stream has no further updates. Exact live top10 are the first 10 survivors in the published top100; at most 12 deletions. Logical L2 and adjacency row counts, no timing. No paid observations of future updates or claims about persistence horizon.",
        summary=records,examples_at_ef48=examples,per_held_out_query=dict(order=['hits10','distinct_L2','adjacency_row_reads'],values=individual))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('/home/kexin/DAC-2027-archive-20261211/data/sift'))
    p.add_argument('--geometry',type=Path,default=ROOT/'build/hbf-ftl-audit/sift-1m-check')
    p.add_argument('--out',type=Path,default=HERE/'sift1m-snapshot.json')
    a=p.parse_args()
    a.out.write_text(json.dumps(run(a),separators=(',',':'))+'\n')

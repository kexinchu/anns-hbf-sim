"""Independently rebuild all returned vector/graph page bytes and graph-to-vector dependencies."""
import argparse
from collections import Counter,defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import struct
import numpy as np

from prepare import HERE,ROOT,GRAPH_BASE,PADDING,ROWS_PER_PAGE,digest


def inspect(out,data,sift,only_completed=False):
    orig_graph=data/'index/sift'
    flat=np.memmap(orig_graph,dtype='<u4',mode='r',offset=24)
    offsets=np.load(sift/'graph-offsets.npy',mmap_mode='r')
    n=len(offsets)-1
    raw=np.memmap(data/'sift_base.fvecs',dtype='<i4',mode='r').reshape(n,129)
    with orig_graph.open('rb') as handle:entry=struct.unpack('<QIIQ',handle.read(24))[2]
    def edges(i):return flat[offsets[i]+1:offsets[i+1]]
    static={entry,*map(int,edges(entry))}
    fresh_hash={}
    def checksum(page):
        if page not in fresh_hash:
            if page<GRAPH_BASE:
                value=raw[page*8:page*8+8,1:].tobytes()
            else:
                base=(page-GRAPH_BASE)*ROWS_PER_PAGE
                mat=np.full((32,32),PADDING,dtype='<u4')
                for i in range(32):
                    e=edges(base+i)
                    mat[i,:len(e)]=e
                value=mat.tobytes()
            assert len(value)==4096
            fresh_hash[page]=hashlib.sha256(value).hexdigest()
        return fresh_hash[page]
    cases={}
    for threshold in (0,262):
        ref=json.loads((HERE.parent/'sift-hbf'/f'graph-x{threshold}.json').read_text())
        for mode in ('resident','device','entry-neighbors'):
            tag=f'{mode}-x{threshold}'
            path=out/(tag+'.json')
            if only_completed and not path.exists():continue
            rec=json.loads(path.read_text())
            assert digest(out/rec['ledger'])==rec['ledger_sha256']
            assert digest(out/rec['migration_log'])==rec['migration_sha256']
            pergroup=defaultdict(list)
            with gzip.open(out/rec['ledger'],'rt') as s:
                for r in csv.DictReader(s,delimiter='\t'):
                    p=int(r['page'])
                    assert r['sha256']==checksum(p)
                    k=int(r['query']),int(r['round']),r['label']
                    pergroup[k].append((p,int(r['offered_ps']),int(r['group_done_ps'])))
            total=Counter()
            for q in rec['cases']:
                qid=q['qid'];prior=ref['results'][qid]
                assert q['parents']==prior['parents'] and q['answer']==prior['answer']
                assert q['frontier_digests']==prior['frontier_digests']
                seen={entry}
                prior_done=q['begin_ps']
                def consume(step,label,pages):
                    nonlocal prior_done
                    items=pergroup.pop((qid,step,label),[])
                    assert sorted(x[0] for x in items)==sorted(pages)
                    if not items:return
                    assert all(t==prior_done and end==items[0][2] for _,t,end in items)
                    assert items[0][2]>prior_done
                    prior_done=items[0][2]
                    total[label]+=len(items)
                consume(-1,'vector',{entry//8})
                for step,parents in enumerate(prior['parents']):
                    hbf_parents=[] if mode=='resident' else [p for p in parents if mode=='device' or p not in static]
                    consume(step,'adjacency',{GRAPH_BASE+p//32 for p in hbf_parents})
                    children={int(v) for p in parents for v in edges(p)}-seen
                    consume(step,'vector',{p//8 for p in children})
                    seen|=children
                assert q['end_ps']==prior_done and len(seen)==q['visited']
            assert not pergroup
            with gzip.open(out/rec['migration_log'],'rt') as s:
                commits=Counter('graph' if int(r['logical_block_page'])>=GRAPH_BASE else 'vectors'
                                for r in csv.DictReader(s,delimiter='\t') if r['event']=='COMMIT')
            assert commits['graph']==rec['graph_migrations'] and commits['vectors']==rec['vector_migrations']
            cases[tag]=dict(verified_vector_returns=total['vector'],verified_graph_returns=total['adjacency'],
                            verified_parent_rounds=64,verified_ordered_answers=4)
    packed_hash={}
    def packed_checksum(page):
        if page not in packed_hash:
            content=bytearray(4096)
            for i in range(6):
                n=6*page+i
                if n>=len(raw):break
                at=640*i
                content[at:at+512]=raw[n,1:].tobytes()
                line=np.full(32,PADDING,dtype='<u4');e=edges(n);line[:len(e)]=e
                content[at+512:at+640]=line.tobytes()
            packed_hash[page]=hashlib.sha256(content).hexdigest()
        return packed_hash[page]
    for threshold in (0,262):
        tag=f'packed-x{threshold}'
        if only_completed and not (out/(tag+'.json')).exists():continue
        rec=json.loads((out/(tag+'.json')).read_text())
        ref=json.loads((HERE.parent/'sift-hbf'/f'graph-x{threshold}.json').read_text())
        assert digest(out/rec['ledger'])==rec['ledger_sha256']
        pergroup=defaultdict(list)
        for q in rec['cases']:
            prior=ref['results'][q['qid']]
            assert q['answer']==prior['answer'] and q['parents']==prior['parents']
            assert q['frontier_digests']==prior['frontier_digests']
            seen={entry}
            pergroup[q['qid'],-1]=[entry//6]
            for step,parents in enumerate(prior['parents']):
                kids={int(v) for p in parents for v in edges(p)}-seen
                pergroup[q['qid'],step]=sorted({v//6 for v in kids})
                seen|=kids
        got=defaultdict(list)
        periods={}
        with gzip.open(out/rec['ledger'],'rt') as stream:
            for r in csv.DictReader(stream,delimiter='\t'):
                i=int(r['page']);key=int(r['query']),int(r['round'])
                assert r['sha256']==packed_checksum(i)
                got[key].append(i)
                timing=int(r['offered_ps']),int(r['group_done_ps'])
                assert periods.setdefault(key,timing)==timing
        assert {k:sorted(v) for k,v in got.items()}==dict(pergroup)
        prior_end=None
        for q in rec['cases']:
            qid=q['qid']
            begin=periods[qid,-1][0]
            if prior_end is not None:assert prior_end==begin
            prior_end=begin
            for step in range(-1,len(q['parents'])):
                start,end=periods[qid,step]
                assert prior_end==start and end>start
                prior_end=end
            assert prior_end-begin==q['total_ps']
        cases[tag]=dict(verified_vector_returns=sum(map(len,got.values())),verified_graph_returns=0,
                        co_located_records=True,verified_parent_rounds=64,verified_ordered_answers=4)
    return dict(cases=cases,unique_page_payloads_checked=len(fresh_hash)+len(packed_hash),
                total_page_returns=sum(r['verified_vector_returns']+r['verified_graph_returns'] for r in cases.values()))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=HERE)
    p.add_argument('--data',type=Path,default=Path('/home/kexin/DAC-2027-archive-20261211/data/sift'))
    p.add_argument('--sift',type=Path,default=ROOT/'build/hbf-ftl-audit/sift-1m-check')
    args=p.parse_args()
    report=inspect(args.out,args.data,args.sift)
    (args.out/'independent.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))

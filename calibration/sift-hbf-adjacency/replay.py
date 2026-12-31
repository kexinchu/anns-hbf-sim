"""Measure graph routing with resident, on-demand, and entry-neighborhood adjacency."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import numpy as np

from prepare import GRAPH_BASE,HERE,ROOT,PADDING,ROWS_PER_PAGE,VECTOR_PAGES,digest

REF=HERE.parent/'sift-hbf'
source=importlib.util.spec_from_file_location('sift_reference',REF/'replay.py')
sift=importlib.util.module_from_spec(source)
source.loader.exec_module(sift)


def graph(query,entry,distances,neighbors):
    seen={entry}
    expanded=set()
    ranked={entry:int(distances(np.array([entry]),-1)[0])}
    path=[]
    for step in range(16):
        best=sorted(ranked,key=lambda i:(ranked[i],i))[:64]
        parents=[i for i in best if i not in expanded][:2]
        if not parents:break
        path.append(parents)
        expanded.update(parents)
        ids=sorted({i for row in neighbors(parents,step) for i in row}-seen)
        if ids:
            scores=distances(np.array(ids),step)
            ranked.update(zip(ids,map(int,scores),strict=True))
            seen.update(ids)
    return sorted(ranked,key=lambda i:(ranked[i],i))[:10],path,len(ranked)


def run(task):
    mode,x,args=task
    label=f'{mode}-x{x}'
    meta=json.loads((args.scratch/'image.json').read_text())
    words,offsets,entry=sift.rpath(args.data,args.sift)['graph']
    def source_row(n):
        return tuple(map(int,words[offsets[n]+1:offsets[n+1]]))
    # The cache population is fixed by graph topology, before reading any queries.
    fixed={entry,*source_row(entry)} if mode=='entry-neighbors' else set()
    pinned={v:source_row(v) for v in fixed}
    packed=np.memmap(args.scratch/'combined.payload',mode='r',dtype='u1').reshape(-1,4096)
    reference=json.loads((REF/f'graph-x{x}.json').read_text())
    assert digest(args.server)==reference['server_sha256']
    queries=sift.vec_file(args.data/'sift_query.fvecs',128,'<f4')
    ledger=args.out/(label+'-pages.tsv.gz')
    migration=args.out/(label+'-migrations.tsv.gz')
    with tempfile.TemporaryDirectory() as tmp,gzip.open(ledger,'wt') as log:
        trace=Path(tmp)/'events'
        log.write('query\tround\tlabel\tpage\toffered_ps\tgroup_done_ps\tsha256\n')
        with sift.AddressMedia(args.server,(args.scratch/'combined.pages',args.scratch/'combined.payload'),
                               sift.TIMING,x,x>0,trace) as io:
            initial=io.inventory()
            rows=[]
            for qid in sift.QIDS:
                expected=reference['results'][qid]
                query=queries[qid]
                ticks=Counter();counts=Counter();frontiers=[]
                row_count=host_rows=0
                start=io.now
                def fetch(pages,kind,iteration):
                    start_group=io.now
                    data=io.fetch_pages(sorted(pages),0,sift.PAGE)
                    ticks[kind]+=io.now-start_group;counts[kind]+=len(data)
                    for p,b in data.items():
                        idx=p if kind=='vector' else VECTOR_PAGES+(p-GRAPH_BASE)
                        assert b==packed[idx].tobytes()
                        log.write(f'{qid}\t{iteration}\t{kind}\t{p}\t{start_group}\t{io.now}\t{hashlib.sha256(b).hexdigest()}\n')
                    return data
                def distances(ids,step):
                    frontier=sift.ids_digest(ids)
                    assert frontier==expected['frontier_digests'][len(frontiers)]
                    frontiers.append(frontier)
                    buffers=fetch(np.unique(ids//8).tolist(),'vector',step)
                    found=np.stack([np.frombuffer(buffers[int(i)//8],'<f4',128,offset=int(i)%8*512) for i in ids])
                    return sift.score(found,query)
                def neighbors(nodes,step):
                    nonlocal row_count,host_rows
                    row_count+=len(nodes)
                    if mode=='resident':
                        host_rows+=len(nodes)
                        return [source_row(n) for n in nodes]
                    missing=[n for n in nodes if n not in pinned]
                    host_rows+=len(nodes)-len(missing)
                    pages={GRAPH_BASE+n//ROWS_PER_PAGE for n in missing}
                    data=fetch(pages,'adjacency',step) if pages else {}
                    ret=[]
                    for n in nodes:
                        if n in pinned:
                            ret.append(pinned[n]);continue
                        buf=data[GRAPH_BASE+n//ROWS_PER_PAGE]
                        stored=np.frombuffer(buf,'<u4',32,offset=(n%ROWS_PER_PAGE)*128)
                        actual=tuple(map(int,stored[stored!=PADDING]))
                        assert actual==source_row(n)  # bare index used only to verify the returned row
                        ret.append(actual)
                    return ret
                answer,path,visited=graph(query,entry,distances,neighbors)
                assert answer==expected['answer'] and path==expected['parents'] and visited==expected['visited']
                assert frontiers==expected['frontier_digests']
                assert io.now-start==sum(ticks.values())
                rows.append(dict(qid=qid,begin_ps=start,end_ps=io.now,total_ps=io.now-start,
                        vector_ps=ticks['vector'],adjacency_ps=ticks['adjacency'],vector_pages=counts['vector'],
                        adjacency_pages=counts['adjacency'],host_parent_rows=host_rows,parent_rows=row_count,
                        visited=visited,parents=path,frontier_digests=frontiers,answer=answer,official_hits=expected['hits']))
            io.command('DRAIN')
            physical=io.physical_counts();maintenance=io.counts();final=io.inventory()
            assert final['reserved']==0 and not maintenance['inflight']
        phy,pressure=sift.trace_counts(trace,x)
        assert phy==physical and pressure['migration_commits']==maintenance['refreshes']
        assert (not x or phy['peak_per_erase_epoch']<=x) and phy['senses_above_x']==0
        commit=Counter()
        with trace.open('rb') as trace_stream,gzip.open(migration,'wt') as retained:
            retained.write('event\tlogical_block_page\tgeneration\ttick\n')
            for line in trace_stream:
                if line.startswith((b'START ',b'COMMIT ')):
                    kind,block,gen,tick=line.split()
                    if kind==b'COMMIT':commit['graph' if int(block)>=GRAPH_BASE else 'vectors']+=1
                    retained.write(f'{kind.decode()}\t{int(block)}\t{int(gen)}\t{int(tick)}\n')
        assert sum(commit.values())==maintenance['refreshes']
    result=dict(mode=mode,threshold=x,server_sha256=digest(args.server),image_sha256=meta['combined_payload_sha256'],
                pool_before=initial,threshold_checks=physical,maintenance=maintenance,pressure=pressure,
                graph_migrations=commit['graph'],vector_migrations=commit['vectors'],pinned_rows=len(fixed),
                pinned_fixed_width_bytes=128*len(fixed),cases=rows,ledger=ledger.name,migration_log=migration.name,
                ledger_sha256=digest(ledger),migration_sha256=digest(migration))
    (args.out/(label+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(label,[round(r['total_ps']/1e9,6) for r in rows],dict(commit),flush=True)
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,default=Path('/home/kexin/DAC-2027-archive-20261211/data/sift'))
    ap.add_argument('--sift',type=Path,default=ROOT/'build/hbf-ftl-audit/sift-1m-check')
    ap.add_argument('--scratch',type=Path,default=ROOT/'build/hbf-ftl-audit/sift-adjacency')
    ap.add_argument('--server',type=Path,default=ROOT/'build/hbf-ftl-audit/rolling_page_server-read-fault-pin')
    ap.add_argument('--out',type=Path,default=HERE)
    ap.add_argument('--jobs',type=int,default=4)
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    meta=json.loads((args.scratch/'image.json').read_text())
    assert meta['combined_payload_sha256']==digest(args.scratch/'combined.payload')
    jobs=[(m,x,args) for x in (262,0) for m in ('resident','device','entry-neighbors')]
    with ProcessPoolExecutor(max_workers=args.jobs) as workers:results=list(workers.map(run,jobs))
    summary={}
    for r in results:
        if r['mode']=='resident':
            assert not any(q['adjacency_pages'] for q in r['cases'])
        for q in r['cases']:assert q['vector_pages']==(832,832,824,645)[q['qid']]
        summary[f"{r['mode']}-x{r['threshold']}"]=dict(query_service_ms=[q['total_ps']/1e9 for q in r['cases']],
                 extra_metadata_ms=[q['adjacency_ps']/1e9 for q in r['cases']],
                 adjacency_pages=sum(q['adjacency_pages'] for q in r['cases']),
                 host_parent_rows=sum(q['host_parent_rows'] for q in r['cases']),
                 graph_migrations=r['graph_migrations'],vector_migrations=r['vector_migrations'])
    (args.out/'result.json').write_text(json.dumps(dict(image=meta,cases=summary),indent=2)+'\n')

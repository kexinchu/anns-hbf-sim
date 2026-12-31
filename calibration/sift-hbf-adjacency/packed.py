"""Compare a co-located vector and adjacency record using a full, separate device image."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import tempfile
from pathlib import Path
import numpy as np
from prepare import HERE,ROOT,VECTOR_PAGES,PADDING,digest
from replay import graph,sift,REF

PER_PAGE=6
RECORD=640
N=1_000_000


def prepare_packed(scratch):
    inp=np.memmap(scratch/'combined.payload',dtype='u1',mode='r')
    vectors=inp[:VECTOR_PAGES*4096].reshape(N,512)
    adjacency=inp[VECTOR_PAGES*4096:].reshape(N,128)
    pages=(N+PER_PAGE-1)//PER_PAGE
    dst=np.memmap(scratch/'packed.payload',dtype='u1',mode='w+',shape=(pages,4096))
    for lower in range(0,pages,2048):
        sub=dst[lower:lower+2048]
        n=min(N-lower*PER_PAGE,len(sub)*PER_PAGE)
        temp=np.zeros((len(sub)*PER_PAGE,RECORD),dtype='u1')
        ix=slice(lower*PER_PAGE,lower*PER_PAGE+n)
        temp[:n,:512]=vectors[ix];temp[:n,512:]=adjacency[ix]
        sub[:,:PER_PAGE*RECORD]=temp.reshape(len(sub),PER_PAGE*RECORD)
        sub[:,PER_PAGE*RECORD:]=0
    del dst
    (scratch/'packed.pages').write_text(''.join(f'{p}\n' for p in range(pages)))
    return pages


def run(task):
    x,args=task
    ref=json.loads((REF/f'graph-x{x}.json').read_text())
    assert ref['server_sha256']==digest(args.server)
    words,offsets,entry=sift.rpath(args.data,args.sift)['graph']
    base=np.load(args.data/'sift_base.npy',mmap_mode='r')
    queries=sift.vec_file(args.data/'sift_query.fvecs',128,'<f4')
    packed=np.memmap(args.scratch/'packed.payload',dtype='u1',mode='r').reshape(-1,4096)
    name=f'packed-x{x}'
    ledger=args.out/(name+'-pages.tsv.gz')
    with tempfile.TemporaryDirectory() as temp,gzip.open(ledger,'wt') as pagefile:
        trace=Path(temp)/'events'
        pagefile.write('query\tround\tpage\toffered_ps\tgroup_done_ps\tsha256\n')
        with sift.AddressMedia(args.server,(args.scratch/'packed.pages',args.scratch/'packed.payload'),
                               sift.TIMING,x,x>0,trace) as io:
            initial=io.inventory()
            rows=[]
            for qid in sift.QIDS:
                q=queries[qid];expected=ref['results'][qid]
                saved={}
                history=[];reads=0
                begin=io.now
                def distances(ids,step):
                    nonlocal reads
                    history.append(sift.ids_digest(ids))
                    assert history[-1]==expected['frontier_digests'][len(history)-1]
                    pages=np.unique(ids//PER_PAGE)
                    tick=io.now
                    data=io.fetch_pages(pages.tolist(),0,4096)
                    for p,b in data.items():
                        assert b==packed[p].tobytes()
                        pagefile.write(f'{qid}\t{step}\t{p}\t{tick}\t{io.now}\t{hashlib.sha256(b).hexdigest()}\n')
                    reads+=len(data)
                    values=[]
                    for node in ids:
                        n=int(node);page,slot=divmod(n,PER_PAGE);at=slot*RECORD
                        vec=np.frombuffer(data[page],'<f4',128,offset=at)
                        edges=np.frombuffer(data[page],'<u4',32,offset=at+512)
                        # Copy the native-width row; no source graph data enters the live search.
                        saved[n]=edges.copy()
                        assert np.array_equal(vec,base[n])
                        assert np.array_equal(edges[edges!=PADDING],words[offsets[n]+1:offsets[n+1]])
                        values.append(vec)
                    return sift.score(np.stack(values),q)
                def neighbors(nodes,step):
                    return [list(map(int,saved[p][saved[p]!=PADDING])) for p in nodes]
                ans,parents,visited=graph(q,entry,distances,neighbors)
                assert ans==expected['answer'] and parents==expected['parents']
                assert history==expected['frontier_digests'] and visited==len(saved)==expected['visited']
                rows.append(dict(qid=qid,total_ps=io.now-begin,pages=reads,rounds=len(history),answer=ans,
                        frontier_digests=history,parents=parents,official_hits=expected['hits'],
                        peak_transient_adjacency_payload_bytes=len(saved)*128))
            io.command('DRAIN')
            stats=io.counts();rd=io.physical_counts();end=io.inventory()
        four,pr=sift.trace_counts(trace,x)
        assert rd==four and stats['refreshes']==pr['migration_commits'] and end['reserved']==0
        assert rd['senses_above_x']==0
    result=dict(mode='packed',threshold=x,record_bytes=RECORD,rows_per_page=PER_PAGE,
                full_pages=len(packed),stored_bytes=packed.nbytes,initial=initial,
                cases=rows,physical=rd,maintenance=stats,ledger=ledger.name,ledger_sha256=digest(ledger),
                server_sha256=digest(args.server),image_sha256=digest(args.scratch/'packed.payload'))
    (args.out/(name+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(name,[round(q['total_ps']/1e9,6) for q in rows],stats['refreshes'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('/home/kexin/DAC-2027-archive-20261211/data/sift'))
    p.add_argument('--sift',type=Path,default=ROOT/'build/hbf-ftl-audit/sift-1m-check')
    p.add_argument('--scratch',type=Path,default=ROOT/'build/hbf-ftl-audit/sift-adjacency')
    p.add_argument('--server',type=Path,default=ROOT/'build/hbf-ftl-audit/rolling_page_server-read-fault-pin')
    p.add_argument('--out',type=Path,default=HERE)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    prepare_packed(args.scratch)
    with ProcessPoolExecutor(max_workers=2) as w:list(w.map(run,[(x,args) for x in (0,262)]))

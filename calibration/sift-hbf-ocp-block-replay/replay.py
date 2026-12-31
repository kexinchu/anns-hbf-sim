"""Run complete q0 IVF/graph vector reads against sparse migration or OCP same-DLU whole-block replay."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'slug-hbf-anns'))
from replay import AUDIT, DATA, SIFT, sift

STRIDE=256  # 16 host channels x 16 banks x one die
BLOCK=256
TIMING=(1,1,2_720_000,75_000_000,2_000_000_000,3)


def page_zero(p):
    return p - (p//STRIDE % BLOCK)*STRIDE


def source_page(p, corpus):
    if p < len(corpus)//8:
        return corpus[p*8:p*8+8].tobytes()
    # Outside the 1M-vector dataset. Supply defined nonzero host data even for
    # these non-application addresses, so no erased-cell value is presumed.
    return hashlib.shake_256(f'sift-ocp-image-padding-{p}'.encode()).digest(sift.PAGE)


def sample(arm):
    corpus=sift.vec_file(DATA/'sift_base.fvecs',128,'<f4')
    query=sift.vec_file(DATA/'sift_query.fvecs',128,'<f4')[0]
    truth=sift.vec_file(DATA/'sift_groundtruth.ivecs',100,'<i4')[0,:10].tolist()
    meta=sift.rpath(DATA,SIFT)[arm]
    algorithm=sift.ivf if arm=='ivf' else sift.graph_search
    ids_by_group=[]
    def resident(ids):
        ids_by_group.append(ids.copy())
        return sift.score(corpus[ids],query)
    answer,_=algorithm(query,meta,resident)
    reference=json.loads((HERE.parent/'sift-hbf'/f'{arm}-x0.json').read_text())['results'][0]
    assert answer==reference['answer'] and [sift.ids_digest(x) for x in ids_by_group]==reference['frontier_digests']
    return corpus,query,truth,meta,algorithm,answer,ids_by_group


def prepare(arm,scratch):
    corpus,_,_,_,_,_,groups=sample(arm)
    pages=sorted({int(p) for ids in groups for p in ids//8})
    blocks=sorted({page_zero(p) for p in pages})
    out=scratch/arm
    out.mkdir(exist_ok=True,parents=True)
    (out/'listed.pages').write_text(''.join(f'{p}\n' for p in pages))
    with (out/'listed.payload').open('wb') as f:
        for p in pages:
            f.write(source_page(p,corpus))
    with (out/'host-full-blocks.payload').open('wb') as f:
        for base in blocks:
            for i in range(BLOCK):
                f.write(source_page(base+i*STRIDE,corpus))
    target=int(np.unique(groups[0]//8)[0])
    row=dict(listed=len(pages),blocks=len(blocks),target=target,source_zero=page_zero(target),
             target_mapped=sorted(p for p in pages if page_zero(p)==page_zero(target)),
             expected_block_bytes=BLOCK*sift.PAGE,page_stride=STRIDE,
             file_sha256={f:sift.sha256(out/f) for f in ('listed.pages','listed.payload','host-full-blocks.payload')})
    (out/'input.json').write_text(json.dumps(row,indent=2)+'\n')
    return row


def run(server,arm,mode,scratch,evidence,timing=TIMING,label=None):
    corpus,query,truth,meta,algorithm,answer,groups=sample(arm)
    folder=scratch/arm
    inp=json.loads((folder/'input.json').read_text())
    for name,expected in inp['file_sha256'].items():
        assert sift.sha256(folder/name)==expected
    target=inp['target']
    opts=['--ocp-512gib']
    if mode.startswith('ocp'):
        opts+=['--ocp-block-replay',str(folder/'host-full-blocks.payload')]
    if mode.endswith('cecc'):
        opts+=['--cecc-at',str(target),'1']
    trace=folder/((label or mode)+'.trace')
    pq=folder/'listed.pages',folder/'listed.payload'
    total=0
    frontiers=0
    digest=hashlib.sha256()
    with sift.AddressMedia(server,pq,timing,0,False,trace,options=tuple(opts),frames=8) as m:
        def from_hbf(ids):
            nonlocal total,frontiers
            assert np.array_equal(groups[frontiers],ids)
            pages=np.unique(ids//8).tolist()
            result=m.fetch_pages(pages,0,sift.PAGE)
            for p in pages:
                buf=result[p]
                assert buf==source_page(p,corpus)
                digest.update(p.to_bytes(4,'little')+buf)
            parts=[np.frombuffer(result[int(i)//8],dtype='<f4',count=128,offset=int(i%8)*512) for i in ids]
            total+=len(pages)
            frontiers+=1
            return sift.score(np.stack(parts),query)
        computed,_=algorithm(query,meta,from_hbf)
        assert computed==answer and frontiers==len(groups)
        response=m.now
        m.command('DRAIN')
        finish=m.now
        counts=m.counts()
        assert counts['refreshes']==int(mode.endswith('cecc'))
        rd=m.physical_counts()
        m.send('HBM-STAGE')
        stage=m.receive()
        assert stage[0]=='HBM-STAGE'
        stacks, channels, pcs, burst_bytes, interleave, capacity=map(int,stage[1:7])
        bursts, busy_ps=list(map(int,stage[7::2])),list(map(int,stage[8::2]))
        assert len(bursts)==len(busy_ps)==stacks*channels*pcs and sift.PAGE%burst_bytes==0
        foreground_bursts=total*2*(sift.PAGE//burst_bytes)
        mirror_bursts=counts['programs']*(sift.PAGE//burst_bytes) if mode.startswith('ocp') else 0
        copy_bursts=counts['copy_reads']*2*(sift.PAGE//burst_bytes)
        assert sum(bursts)==foreground_bursts+mirror_bursts+copy_bursts
        staging=dict(stacks=stacks,channels=channels,pcs=pcs,burst_bytes=burst_bytes,
                     interleave_bytes=interleave,capacity_bytes=capacity,per_lane_bursts=bursts,
                     per_lane_busy_ps=busy_ps,foreground_bursts=foreground_bursts,
                     host_mirror_bursts=mirror_bursts,nand_copy_staging_bursts=copy_bursts)
        m.send(f'MAP {target}')
        mapping=list(map(int,m.receive()[1:]))
        for p in inp['target_mapped']:
            assert m.fetch_pages([p],0,sift.PAGE)[p]==source_page(p,corpus)
    # Only count operations after trace time zero. Server starts issuing traces
    # after installing its initial image. Native (channel,die,bank,block,row)
    # coordinates rather than vector IDs identify the physical program targets.
    ops={}
    for line in trace.read_text().splitlines():
        fields=line.split()
        if len(fields)>=9 and fields[0]=='NAND' and fields[1] in ('erase-issue','program-issue'):
            ops.setdefault(fields[1],[]).append(list(map(int,fields[4:9])))
    programs=ops.get('program-issue',[])
    if mode=='ocp-cecc':
        base=inp['source_zero']
        want=[[base%16,0,base//16%16,base//(STRIDE*BLOCK),i] for i in range(BLOCK)]
        assert programs==want, (programs[:2],len(programs))
    if mode.endswith('control'):
        assert not programs
    # Preserve the original native event lines (including both endpoints of
    # every media operation) so the independent audit runs without the binary.
    ledger=evidence/f'{arm}-{label or mode}.trace.gz'
    with trace.open('rb') as src, ledger.open('wb') as dst:
        with gzip.GzipFile(filename='',fileobj=dst,mode='wb',mtime=0) as out:
            for line in src:
                if line.startswith((b'OCP-',b'CECC-',b'FG-ISSUE ',b'FG-COMPLETE ',b'START ',b'COMMIT ',
                                    b'NAND sense-',b'NAND erase-',b'NAND program-')):
                    out.write(line)
    return dict(answer=computed,top10_hits=len(set(truth)&set(computed)),frontiers=frontiers,
        returned_pages=total,returned_bytes=sift.PAGE*total,payload_sha256=digest.hexdigest(),
        query_response_ps=response,drained_ps=finish,ftl=counts,physical=rd,exported_mapping=mapping,
        program_count=len(programs),erase_targets=ops.get('erase-issue',[]),
        first_program=programs[:1],last_program=programs[-1:],trace_sha256=sift.sha256(trace),
        ledger=ledger.name,ledger_sha256=sift.sha256(ledger),staging=staging)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--server',type=Path,default=AUDIT/'read-error-build/rolling_page_server')
    ap.add_argument('--scratch',type=Path,default=AUDIT/'sift-ocp-replay')
    ap.add_argument('--prepare-only',action='store_true')
    ap.add_argument('--media-grid',action='store_true',
                    help='vary tPROG and tBERS with the query, full mirror, and CECC fixed')
    ap.add_argument('--arm',choices=('ivf','graph'),required=True)
    ap.add_argument('--modes',nargs='+',choices=('migration-control','ocp-control','migration-cecc','ocp-cecc'),
                    default=['migration-control','ocp-control','migration-cecc','ocp-cecc'])
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    if args.prepare_only:
        print(prepare(args.arm,args.scratch))
        return
    inp=json.loads((args.scratch/args.arm/'input.json').read_text())
    server_sha256=sift.sha256(args.server)
    out=args.out or HERE/(args.arm+'.json')
    out.parent.mkdir(exist_ok=True,parents=True)
    if args.media_grid:
        base=json.loads(out.read_text())
        assert base['server_sha256']==server_sha256 and base['image']==inp
        base_run=base['cases']['ocp-cecc']
        sweep=[]
        for prog_us,erase_us in ((75,100),(100,100),(100,2000)):
            timing=(*TIMING[:3],prog_us*1000000,erase_us*1000000,TIMING[-1])
            label=f'program-{prog_us}-erase-{erase_us}'
            row=run(args.server,args.arm,'ocp-cecc',args.scratch,out.parent,timing,label)
            assert row['payload_sha256']==base_run['payload_sha256'] and row['answer']==base_run['answer']
            assert row['ftl']==base_run['ftl'] and row['physical']==base_run['physical']
            sweep.append(dict(tprog_ps=timing[3],terase_ps=timing[4],result=row))
        assert sift.sha256(args.server)==server_sha256
        grid=dict(server_sha256=server_sha256,reference=out.name,sweep=sweep)
        out.with_name(out.stem+'-media-grid.json').write_text(json.dumps(grid,indent=2)+'\n')
        return
    results={}
    for mode in args.modes:
        results[mode]=run(args.server,args.arm,mode,args.scratch,out.parent)
        print(args.arm,mode,results[mode]['ftl'],flush=True)
    assert len({r['payload_sha256'] for r in results.values()})==1
    assert server_sha256==sift.sha256(args.server)
    out.write_text(json.dumps(dict(server_sha256=server_sha256,media_timing_ps=TIMING[2:5],
                                   image=inp,cases=results),indent=2)+'\n')


if __name__=='__main__':
    main()

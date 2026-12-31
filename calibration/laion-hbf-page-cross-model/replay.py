"""Replay original q0 IVF/graph pages at local HBF issue times in a pinned FlashLab build."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import hashlib
from io import TextIOWrapper
import json
import os
from pathlib import Path
import subprocess
import sys

PAGE = 4096
DIES = 2
BANKS = 16
CHANNELS = 2
BLOCKS = 64
PAGES_PER_BLOCK = 256
READ_PS = 2_720_000
PIN = '8ab183cc511770649c084eb58b048aabfc60afbc'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def physical(page):
    block, rem = divmod(page, PAGES_PER_BLOCK * BANKS * DIES * CHANNELS)
    row, rem = divmod(rem, BANKS * DIES * CHANNELS)
    die, rem = divmod(rem, BANKS * CHANNELS)
    bank, ch = divmod(rem, CHANNELS)
    return ch, die, bank, block, row


def flash_page(coords):
    ch, die, bank, block, row = coords
    linear = ((((ch * DIES + die) * BANKS + bank) * BLOCKS + block) * PAGES_PER_BLOCK + row)
    rem, out_row = divmod(linear, PAGES_PER_BLOCK)
    rem, out_block = divmod(rem, BLOCKS)
    rem, out_bank = divmod(rem, BANKS)
    out_ch, out_die = divmod(rem, DIES)
    assert coords == (out_ch, out_die, out_bank, out_block, out_row)
    return linear


def prepare_input(closure, out, arm):
    out.mkdir(parents=True, exist_ok=True)
    source = closure/arm
    fixture = json.loads((source/'result.json').read_text())
    rounds_path = source/fixture['resident_rounds']['file']
    assert sha(rounds_path) == fixture['resident_rounds']['sha256']
    both_queries = json.loads(rounds_path.read_text())
    rounds = both_queries[0]
    reference = fixture['profiles']['physical_no_trigger']
    q = reference['records'][0]
    assert q['query'] == 0 and len(rounds) == q['fetch_rounds']
    assert hashlib.sha256(json.dumps(rounds,separators=(',',':')).encode()).hexdigest() == q['checked_round_page_sets_sha256']
    gaps = reference['modeled_gpu_wait_ps'][0]
    assert len(gaps) == (3 if arm == 'ivf' else 74)
    pages = sorted({p for batch in rounds for p in batch})
    image = out/'corpus.pages'
    image.write_text(''.join(f'{p}\n' for p in pages))
    # Recover the real q0 vector bytes from the CUDA-checked compact image,
    # while programming each at its original corpus address in this run.
    all_pages = sorted({p for query in both_queries for batch in query for p in batch})
    position = {p:i for i,p in enumerate(all_pages)}
    assert sha(source/'payload.bin') == fixture['payload_sha256']
    with (source/'payload.bin').open('rb') as corpus, (out/'q0.payload.bin').open('wb') as selected:
        for p in pages:
            corpus.seek(position[p]*PAGE)
            raw = corpus.read(PAGE)
            assert len(raw) == PAGE
            selected.write(raw)
    commands = [f'MAP {p}' for p in pages] + ['BEGIN']
    cursor = iter(gaps)
    def wait():
        t = next(cursor)
        if t:
            commands.append(f'WAIT {t}')
    wait()
    for batch in rounds:
        wait()   # candidate search (IVF) or frontier (graph)
        commands.append(f'READ bank {len(batch)} ' + ' '.join(f'{p*PAGE} {PAGE}' for p in batch))
        wait()   # exact scores
        if arm == 'graph-exact':
            wait()   # beam merge
    if arm == 'graph-exact':
        wait()   # ordered top10 return
    assert next(cursor,None) is None
    commands += ['RD-PHYS','DRAIN','QUIT']
    script = out/'local.protocol'
    script.write_text('\n'.join(commands)+'\n')
    return rounds, pages, q['answer']


def local(server, closure, root, arm):
    out = root/arm
    rounds, pages, answer = prepare_input(closure, out, arm)
    trace = out/'local.trace'
    image, script = out/'corpus.pages', out/'local.protocol'
    env = {k:v for k,v in os.environ.items() if not k.startswith('HBF_PAYLOAD_')}
    args = [server,image,'--ftl','0','2','2',str(READ_PS),'75000000','2000000000','1']
    with script.open() as src, (out/'local.stdout').open('w') as dst:
        subprocess.run(args,stdin=src,stdout=dst,stderr=subprocess.PIPE, text=True,check=True,
                       env={**env,'HBF_FTL_TRACE':str(trace),'HBF_PAYLOAD_IMAGE':str(out/'q0.payload.bin')},timeout=900)
    return parse_local(out, rounds, pages, answer)


def prefix_rows(pages):
    rows=defaultdict(list)
    for page in pages:
        coords=physical(page)
        rows[coords[:-1]].append(coords[-1])
    return rows


def parse_local(out, rounds, pages, answer):
    mappings, ready, reads = {}, [], []
    with (out/'q0.payload.bin').open('rb') as fixture:
        expected_payloads = {p:fixture.read(PAGE) for p in pages}
    for line in (out/'local.stdout').read_text().splitlines():
        v = line.split()
        if v[0] == 'MAP':
            logical, generation, *coord = map(int,v[1:])
            assert generation == 0 and tuple(coord) == physical(logical), (v,physical(logical))
            mappings[logical] = tuple(coord)
        elif v[0] == 'PAGE':
            assert int(v[2]) == PAGE
            assert bytes.fromhex(v[4]) == expected_payloads[int(v[1])//PAGE]
            ready.append((int(v[1])//PAGE,int(v[3])))
        elif v[0] == 'READ':
            reads.append(dict(done_ps=int(v[1]), senses=int(v[2]), peak_frames=int(v[5]),ready=ready))
            ready=[]
        elif v[0] == 'RD-PHYS':
            assert int(v[2]) == 0 and int(v[1]) == sum(r['senses'] for r in reads)
    assert mappings.keys() == set(pages) and len(rounds)==len(reads)
    records, complete = {}, {}
    sense_events = defaultdict(list)
    trace=out/'local.trace'
    with trace.open('rb') as f:
        for line in f:
            if line.startswith(b'FG-'):
                tag, rid, addr, size, tick = line.split()
                rid,p,size,tick = int(rid),int(addr)//PAGE,int(size),int(tick)
                assert size == PAGE
                if tag == b'FG-ISSUE':
                    assert rid not in records
                    records[rid] = dict(id=rid,page=p,physical=physical(p),issue_ps=tick)
                elif tag == b'FG-COMPLETE':
                    assert rid not in complete
                    complete[rid] = p,tick
                else:
                    raise ValueError(tag)
            elif line.startswith(b'NAND sense-issue '):
                _,_,tick,_,*coord = line.split()
                sense_events[tuple(map(int,coord))].append(int(tick))
    assert len(records)==sum(map(len,rounds)) and records.keys()==complete.keys()
    ids=iter(sorted(records))
    for i,(batch,report) in enumerate(zip(rounds,reads,strict=True)):
        assert len(batch)==len(set(batch)) and sorted(p for p,_ in report['ready'])==sorted(batch)
        ids_by_page={p:tick for p,tick in report['ready']}
        group=[records[next(ids)] for _ in batch]
        assert sorted(r['page'] for r in group)==sorted(batch)
        assert 1<=report['peak_frames']<=8
        for r in group:
            page,tick=complete[r['id']]
            assert page==r['page'] and r['issue_ps']<=tick<=ids_by_page[page]<=report['done_ps']
            r.update(round=i,local_done_ps=tick,staged_ps=ids_by_page[page])
            events=sense_events.get(r['physical'],[])
            senses=sum(r['issue_ps']<=e<=tick for e in events)
            assert senses in (0,1)
            r['local_sense']=senses
        assert sum(r['local_sense'] for r in group)==report['senses']
    assert sum(r['local_sense'] for r in records.values())==sum(map(len,sense_events.values()))
    data=list(records.values())
    meta=dict(pages=len(pages),requests=len(data),rounds=len(rounds),peak_frames=max(x['peak_frames'] for x in reads),
              programmed_prefix_pages=sum(max(rows)+1 for rows in prefix_rows(pages).values()),
              absolute_time_from_ready=True,original_top10=answer, q0_payload_sha256=sha(out/'q0.payload.bin'))
    (out/'local.json').write_text(json.dumps(dict(meta=meta,requests=data))+'\n')
    return data,meta


def external(donor, out, records):
    sys.path.insert(0,str(donor))
    import hbfsim
    from hbfsim_client import Transaction
    options={'hbf-stacks':1, 'hbf-channels':CHANNELS, 'hbf-dies-per-channel':DIES,
             'hbf-planes-per-die':BANKS, 'hbf-blocks-per-plane':BLOCKS, 'hbf-pages-per-block':PAGES_PER_BLOCK,
             'hbf-speed-grade':1, 'hbf-gc-low-watermark-pages':0, 'hbf-thermal-enable':False, 'hbf-read-ns':READ_PS/1000}
    static_blocks=max(r['physical'][3] for r in records)+1
    receipt=out/'flashlab'
    # One session and a single batch preserve the read timestamps at ps resolution
    # and native resource state across graph rounds, with no artificial barriers.
    with hbfsim.open_session('4hbm-4hbf',options=options,out_dir=receipt,static_hbf_blocks_per_plane=static_blocks) as s:
        tx=[Transaction(id=f"r{r['id']}",target='HBF_PHYSICAL',op='R',addr=flash_page(tuple(r['physical']))*PAGE,
                        bytes=PAGE,issue_ns=r['issue_ps']/1000) for r in records]
        batch=s.run(tx,completions=True)
        assert batch.batch_origin_ns==0 and len(batch.completions)==len(tx)
        by_id={r.id:r for r in batch.completions}
        for r,x in zip(records,tx,strict=True):
            c=by_id.pop(x.id)
            assert c.logical_bytes==PAGE and c.physical_bytes in (0,PAGE)
            assert abs(c.arrival_ns*1000-r['issue_ps']) < 1e-3, (c.arrival_ns,r['issue_ps'])
            r.update(flash_address=x.addr,flash_start_ns=c.start_ns,flash_done_ns=c.finish_ns,
                     flash_sense=c.physical_bytes//PAGE)
        assert not by_id
    return dict(options=options,static_blocks_per_plane=static_blocks)


def distribution(values):
    import numpy as np
    q=np.quantile(values,(0,0.5,0.95,0.99,1))
    return dict(zip(('min','p50','p95','p99','max'),map(float,q)),mean=float(np.mean(values)))


def peak_outstanding(records, done_ns):
    # At a tie, an already-completed read no longer occupies a frame.
    events=[(r['issue_ps']/1000,1) for r in records] + [(done_ns(r),-1) for r in records]
    live=peak=above=0
    for _,delta in sorted(events):
        live+=delta
        peak=max(live,peak)
        above+=delta==1 and live>8
    assert live==0
    return dict(peak=peak,issues_passing_eight=above)


def summarize(out, records, meta):
    by_round=defaultdict(list)
    for r in records:
        by_round[r['round']].append(r)
    def summarize_times(group):
        local=[(r['local_done_ps']-r['issue_ps'])/1000 for r in group]
        flash=[r['flash_done_ns']-r['issue_ps']/1000 for r in group]
        deltas=[b-a for a,b in zip(local,flash,strict=True)]
        return dict(local=distribution(local), flashlab=distribution(flash), flash_minus_local=distribution(deltas))
    rounds=[]
    for j,group in by_round.items():
        start=min(r['issue_ps']/1000 for r in group)
        local=max(r['local_done_ps']/1000 for r in group)
        flash=max(r['flash_done_ns'] for r in group)
        stage=max(r['staged_ps']/1000 for r in group)
        rounds.append(dict(round=j+1, pages=len(group), first_issue_ns=start,local_barrier_ns=local,
                           flash_barrier_ns=flash,local_span_ns=local-start,flash_span_ns=flash-start,
                           barrier_difference_ns=flash-local,local_staging_barrier_ns=stage,
                           flash_max_response_ns=max(r['flash_done_ns']-r['issue_ps']/1000 for r in group),
                           local_max_response_ns=max((r['local_done_ps']-r['issue_ps'])/1000 for r in group)))
    for a,b in zip(rounds,rounds[1:]):
        a['next_round_first_issue_minus_flash_barrier_ns']=b['first_issue_ns']-a['flash_barrier_ns']
        a['next_round_first_issue_minus_local_barrier_ns']=b['first_issue_ns']-a['local_barrier_ns']
        a['next_round_first_issue_minus_local_staged_ns']=b['first_issue_ns']-a['local_staging_barrier_ns']
    order=sorted(records,key=lambda r:r['id'])
    cols=('round','id','page','channel','die','bank','block','page_in_block','local_issue_ps','local_done_ps',
          'local_staged_ps','flash_raw_byte_address','flash_start_ns','flash_done_ns','local_sense','flash_sense')
    with (out/'page-pairs.csv.gz').open('wb') as raw, gzip.GzipFile(
            fileobj=raw, filename='', mode='wb', mtime=0) as compressed, TextIOWrapper(compressed, newline='') as f:
        writer=csv.writer(f)
        writer.writerow(cols)
        for r in order:
            writer.writerow([r['round']+1,r['id'],r['page'],*r['physical'],r['issue_ps'],r['local_done_ps'],
                             r['staged_ps'],r['flash_address'],r['flash_start_ns'],r['flash_done_ns'],
                             r['local_sense'],r['flash_sense']])
    counts=Counter((r['local_sense'],r['flash_sense']) for r in records)
    local_live=peak_outstanding(records,lambda r:r['local_done_ps']/1000)
    assert local_live['peak'] <= meta['peak_frames'] <= 8
    return dict(**meta, per_page_csv=f'{out.name}/page-pairs.csv.gz',
                per_page_csv_sha256=sha(out/'page-pairs.csv.gz'), response_ns=summarize_times(records),
                bank_cache_cross_tab={f'local_{a}_flash_{b}':counts[a,b] for a in (0,1) for b in (0,1)},
                outstanding_hbf=dict(local=local_live,
                                     flashlab=peak_outstanding(records,lambda r:r['flash_done_ns'])),
                round_barrier_difference_ns=distribution([r['barrier_difference_ns'] for r in rounds]),
                next_round_issues_before_external_previous_completes=sum(
                    r['next_round_first_issue_minus_flash_barrier_ns']<0 for r in rounds[:-1]), rounds_detail=rounds)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('server',type=Path)
    parser.add_argument('flashlab',type=Path)
    parser.add_argument('closure',type=Path,help='CUDA closure archive containing real corpus page rounds and sampled waits')
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    server,donor,closure,root=(v.resolve() for v in (args.server,args.flashlab,args.closure,args.output))
    root.mkdir(parents=True,exist_ok=True)
    archive=donor.parent/'flashlab.tar.gz'
    if archive.exists():
        import tarfile
        with tarfile.open(archive) as tar:
            assert tar.pax_headers.get('comment')==PIN
    else:
        assert subprocess.check_output(['git','-C',donor,'rev-parse','HEAD'],text=True).strip()==PIN
    initial_sha=sha(server)
    names=('ivf','graph-exact')
    with ThreadPoolExecutor(max_workers=2) as pool:
        captures=dict(zip(names,pool.map(lambda arm:local(server,closure,root,arm),names)))
    assert sha(server)==initial_sha
    result=dict(flashlab_commit=PIN,flashlab_executable_sha256=sha(donor/'build/hbfsim'),
                eventlab_server_sha256=initial_sha, cuda_closure_verdict_sha256=sha(closure/'verdict.json'),
                page_bytes=PAGE,local_nand_read_ps=READ_PS,arms={})
    for arm,(records,meta) in captures.items():
        config=external(donor,root/arm,records)
        result['arms'][arm]=dict(config=config,**summarize(root/arm,records,meta))
    result['scope']=[
        'Both models use 2 channels, 2 dies per channel, 16 banks/planes per die, grade 1 and configured 2720 ns sense time.',
        'The EventLab sparse image programs the exact q0 corpus bytes at their original addresses and fills earlier rows in each prefix. Each returned 4KiB page is checked byte-for-byte. FlashLab uses pre-set static physical blocks; completion reports physical_bytes=4096 for a miss, 0 for a hit.',
        'Each model starts cold. EventLab READ bank uses 8 frames, recorded CUDA waits and an HBM staging round-trip. Every issued request is mapped via MAP and replayed at its original FG-ISSUE timestamp in one FlashLab batch.',
        'HBF response is issue to local FG-COMPLETE, or issue to FlashLab physical completion. Local FG-COMPLETE is before the write+read HBM staging round-trip and frame release.',
        'The order, first issue of every graph round and within-round refills are fixed by EventLab. FlashLab does not rerun the CUDA search, enforce eight external frames, or feed its completions into new issues.'
    ]
    (root/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()

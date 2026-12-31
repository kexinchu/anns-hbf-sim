"""Same bank topology and identical front-end arrivals, with one endogenous FTL migration toggled."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tests'))
from hbf_retention_contract import Media,PAGE,image,wait_until

ARRIVAL=1_050_000_000
WITNESSES=(2,32)


def run(server,work,threshold):
    pages,payload=image(work,(0,2,32,64))
    trace=work/f'parallel-{threshold}.trace'
    completion={}
    with Media(server,pages,payload,threshold,trace=trace,nand_timing_ps=(2_000_000,100_000_000,1_000_000_000)) as media:
        for page in (0,64):
            assert media.fetch_pages([page],0,PAGE)[page]==bytes([page+1])*PAGE
        wait_until(media,ARRIVAL)
        media.send('READ bank 2 '+' '.join(f'{p*PAGE} {PAGE}' for p in WITNESSES))
        for _ in WITNESSES:
            kind,addr,size,tick,hexdata=media.receive()
            page=int(addr)//PAGE
            assert kind=='PAGE' and int(size)==PAGE and page in WITNESSES and page not in completion
            content=bytes.fromhex(hexdata)
            assert content==bytes([page+1])*PAGE
            completion[page]=dict(host_return_ps=int(tick),bytes_sha256=hashlib.sha256(content).hexdigest())
        tail=media.receive()
        assert tail[0]=='READ'
        media.now=int(tail[1])
        media.command('DRAIN')
        generation=media.page_generation(0)
    lines=[r.split() for r in trace.read_text().splitlines()]
    io={}
    for page in WITNESSES:
        io[page]={}
        for k in ('FG-ISSUE','FG-COMPLETE'):
            matching=[int(r[-1]) for r in lines if r[0]==k and int(r[2])==page*PAGE]
            assert len(matching)==1
            io[page][k]=matching[0]
        io[page].update(completion[page],host_response_us=(completion[page]['host_return_ps']-ARRIVAL)/1e6)
    programs=[(int(r[2]),int(r[3])) for r in lines if r[:2]==['NAND','program-issue']]
    finishes={int(r[3]):int(r[2]) for r in lines if r[:2]==['NAND','program-finish']}
    intervals=[(t,finishes[op]) for t,op in programs]
    commits=[int(r[-1]) for r in lines if r[0]=='COMMIT']
    assert generation==(1 if threshold else 0) and len(commits)==generation
    if threshold:
        assert len(intervals)==2 and intervals[0][0]<ARRIVAL<intervals[0][1]
        assert io[2]['FG-ISSUE']==commits[0] and io[32]['FG-ISSUE']==ARRIVAL
    else:
        assert not intervals and all(data['FG-ISSUE']==ARRIVAL for data in io.values())
    return dict(threshold=threshold,transaction_arrival_ps=ARRIVAL,physical_migration_program_intervals_ps=intervals,
                commit_ps=commits,logical_page0_final_generation=generation,witnesses=io)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--server',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        results=[run(args.server.resolve(),Path(tmp),x) for x in (0,2)]
    args.out.write_text(json.dumps(dict(server_sha256=hashlib.sha256(args.server.read_bytes()).hexdigest(),
        page_geometry='(2,32) are different banks/dies, respectively, from page 0; all share host channel 0',
        time_unit='ps after ready',nand_timing_ps=[2_000_000,100_000_000,1_000_000_000],cases=results),
        indent=2)+'\n')


if __name__=='__main__':main()

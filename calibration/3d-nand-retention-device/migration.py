"""Check program, commit and wear clocks independently on two real server refreshes."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'tests'))
from hbf_retention_contract import Media, PAGE, events, image, wait_until

PS = 10**12
DAY = 86400*PS


def replay(server, work):
    filenames = image(work, (0,64))
    pages, payload = filenames
    trace = work/'operations.trace'
    digest = hashlib.sha256(payload.read_bytes()).hexdigest()
    snapshots = []
    def snapshot(media):
        content = media.fetch_pages([0,64],0,PAGE)
        joined = content[0] + content[64]
        assert hashlib.sha256(joined).hexdigest() == digest
        return dict(after_host_read_ps=media.now, map=list(media.mapping(0)), wear=media.wear())

    with Media(server, pages, payload, threshold=0, retention=(DAY,20_000,0), trace=trace) as media:
        snapshots.append(snapshot(media))
        for generation in (1,2):
            # After the first commit, the next deadline falls shortly before its
            # commit anniversary because page 0 finished ahead of publication.
            wait_until(media, DAY if generation == 1 else first_commit + DAY)
            media.command('DRAIN')
            if generation == 1: first_commit = media.now
            snapshots.append(snapshot(media))
            assert media.page_generation(0) == generation
        assert media.retention_counts() == dict(notices=2,retention_refreshes=2,disturb_refreshes=0,both_refreshes=0)
    all_nand = [(x[1],int(x[2]),tuple(map(int,x[4:9]))) for row in trace.read_text().splitlines()
                if (x:=row.split())[0] == 'NAND']
    writes = [(t,address) for kind,t,address in all_nand if kind=='program-finish']
    erases = [(t,address) for kind,t,address in all_nand if kind=='erase-finish']
    assert len(writes)==4 and len(erases)==2
    first_programs = [(t,a) for t,a in writes if a[-1]==0]
    assert len(first_programs)==2
    due = [d[-1] for d in events(trace,'RET-DUE')]
    commits = [c[-1] for c in events(trace,'COMMIT')]
    assert due == [DAY, first_programs[0][0]+DAY]
    assert all(d<p<c for d,(p,_),c in zip(due,first_programs,commits))
    assert all(state['wear']['total_erases']==snapshots[0]['wear']['total_erases']+i
               for i,state in enumerate(snapshots))
    return dict(server_sha256=hashlib.sha256(server.read_bytes()).hexdigest(),programmed_pages=[0,64],
                two_full_pages_sha256_each_snapshot=digest, temporal_anchor='relative ps after ready',
                no_injected_errors=True, retention_at_reference_20C_ps=DAY,
                snapshots=snapshots, eligible_ps=due, commit_ps=commits,
                successful_program_completions=writes, erase_completions=erases,
                age_at_first_publication_ps=commits[0]-first_programs[0][0],
                commit_anchored_second_due_error_ps=commits[0]+DAY-due[1])


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--server',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    with tempfile.TemporaryDirectory() as work:
        result=replay(args.server.resolve(),Path(work))
    args.out.write_text(json.dumps(result,indent=2)+'\n')

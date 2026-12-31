"""Verify destination retention expiry starts at the replacement's successful page 0."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import replay

LIFE = 100_000_000_000


def run_case(args, case):
    out=args.work/case
    out.mkdir(parents=True,exist_ok=True)
    image=out/'rows'
    image.write_text('0\n64\n')
    trace=out/'events'
    cmd=[args.server,image,'--ftl','2','2','1','2720000','75000000','2000000000','1',
         '--pool','1','--retention',str(LIFE),'85000','1040','--device-spares-per-bank','1']
    if case=='unusable':
        cmd+=['--program-fault','64','unusable','1']
    env={k:v for k,v in os.environ.items() if not k.startswith('HBF_')}
    stdout=subprocess.run(cmd,env={**env,'HBF_FTL_TRACE':str(trace)},text=True,capture_output=True,check=True,
                          input='BEGIN\nREAD bank 2 0 4096 262144 4096\nDRAIN\nWAIT 110000000000\nDRAIN\nRET\nQUIT\n',
                          timeout=90).stdout
    (out/'response').write_text(stdout)
    events=[x.split() for x in trace.read_text().splitlines()]
    first_commit=int(next(x for x in events if x[0]=='COMMIT')[3])
    page_zero=[int(x[2]) for x in events if x[:2]==['NAND','program-finish'] and int(x[-1])==0 and int(x[2])<first_commit]
    failed=[x for x in events if x[0]=='PROGRAM-FAIL']
    assert len(page_zero)==(2 if case=='unusable' else 1) and len(failed)==(case=='unusable')
    notices=[int(x[3]) for x in events if x[0]=='RET-DUE' and int(x[1])==0]
    assert notices==[page_zero[-1]+LIFE],(notices,page_zero)
    return dict(first_migration_destination_page_zero_completions_ps=page_zero,first_publish_ps=first_commit,
                retention_notice_ps=notices[0],lifetime_ps=LIFE,faults=len(failed))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--server',type=Path,default=replay.ROOT/'build/hbf-ftl-audit/rolling_page_server-recovery-4a9854f2')
    p.add_argument('--work',type=Path,default=replay.ROOT/'build/hbf-ftl-audit/laion-program-recovery-age')
    args=p.parse_args()
    assert replay.stack.archive.sha(args.server)==replay.PIN
    result={c:run_case(args,c) for c in ('control','unusable')}
    Path(__file__).with_name('retention-age.json').write_text(json.dumps(dict(server_sha256=replay.PIN,runs=result),indent=2)+'\n')


if __name__=='__main__':
    main()

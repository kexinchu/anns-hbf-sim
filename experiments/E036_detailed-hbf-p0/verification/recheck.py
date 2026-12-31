"""Read-only recheck of T126 evidence. No simulation is run and no archived files are changed."""
import argparse
import json

from exercise import HERE, sha, cases, controls, crosscheck
from independent import audit, check


def read(path):
    return json.loads(path.read_text())


def data_rows(path):
    with path.open() as f:
        return [json.loads(s) for s in f]


def archived_cases(run, table):
    """Bind the raw outputs to archived CLI inputs when the original datasets are unavailable."""
    for name, result in table['cases'].items():
        folder = run/name
        args = read(folder/'argv.json')[1:]
        profile = {key[2:].replace('-', '_'): value if key=='--mode' else int(value)
                   for key,value in zip(args[::2],args[1::2],strict=True)}
        if name == 'defaults':
            check(not args, 'default profile unexpectedly overridden')
            profile = dict(channels=16,dies=4,banks=16,cores=1,core_bytes_ns=16,tr_ps=20000000,
                           mocs=256,mocs_supported=256,qd=64,mode='split',burst_cap=0,
                           egress_bytes=32768,egress_entries=8)
        bad = result=='rejected'
        trace = [] if bad else [tuple(map(int,s.split())) for s in (folder/'input.tsv').read_text().splitlines()]
        yield name,trace,profile,bad


def check_replay(small):
    for folder in [HERE/'first',HERE/'second',HERE/'third']:
        for record in (folder/'checksums.sha256').read_text().splitlines():
            digest, rel = record.split('  ', 1)
            check(sha(folder/rel)==digest, str(folder/rel))
    run = HERE/'third'
    table = read(run/'results.json')
    check(not table['failures'], 'unresolved checks')
    for name, trace, cfg, bad in (archived_cases(run,table) if small else cases()):
        folder = run/name
        status = read(folder/'exit.json')
        if bad:
            check(status['exit'] == 1 and (folder/'stderr.log').stat().st_size > 0 and
                  not (folder/'stdout.jsonl').stat().st_size, name)
        else:
            events = data_rows(folder/'stdout.jsonl')
            metrics = audit(events,trace,cfg)
            check(status['exit']==0 and json.loads(json.dumps(metrics))==table['cases'][name],name)
            if name == 'ranges-burst':
                check(controls(events,trace,cfg)==read(folder/'mutations.json'), 'mutation controls')
    checks = crosscheck(table['cases'])
    check(all(checks.values()) and checks==read(run/'crosschecks.json'), 'comparison controls')
    full = HERE/'full'
    status = read(full/'exit.json')
    check(status['exit']==0 and status['raw_sha']==sha(full/'events.jsonl') and
          status['input_sha']==sha(full/'input.tsv') and status['err_sha']==sha(full/'stderr.log'), 'full window')
    replay = audit(data_rows(full/'events.jsonl'),[(i,0,64) for i in range(257)],
                   dict(qd=257, channels=1, dies=1, banks=1, mocs=16384, mocs_supported=16384,
                        mode='split',burst_cap=0,cores=1,tr_ps=20000000,core_bytes_ns=16))
    check(json.loads(json.dumps(replay))==read(full/'results.json'), 'full window recomputation')
    check(replay['peak_host']==replay['peak_accepted']==16384 and
          replay['elapsed_ps']==257*(20000000+256000)+163+64*341+100, 'saturated window closed form')
    print('Verified independent executions, negative controls, closed forms and ID saturation',flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--small',action='store_true',help='only archived verifier cases, no external data or NumPy')
    args = parser.parse_args()
    check_replay(args.small)
    if args.small:
        return
    import matrix
    import necessary
    import original
    import window
    check(matrix.verify('detailed-001')==read(HERE/'detailed-001.json'), 'matrix')
    generated = original.collect()
    reference = read(HERE/'original.json')
    del generated['numpy'],reference['numpy']
    check(generated==reference and necessary.check_table()==read(HERE/'necessary.json'), 'input or bounds')
    print('Verified 102 archived A cases, 31,143,678 input records and 324 bounds',flush=True)
    for path in sorted(HERE.glob('window-*.json')):
        # JSON represents the pair of analytic lower bounds as an array.
        check(json.loads(json.dumps(window.inspect(path.stem)))==read(path), path.stem)
        print('Verified',path.stem,flush=True)


if __name__=='__main__':
    main()

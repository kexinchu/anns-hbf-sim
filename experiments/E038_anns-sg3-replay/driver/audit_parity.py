"""Read archived comparison tables and replay the full-page HBM write sink only."""
import bisect
import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path

FIELDS='offer handoff accepted sense media finish decode egress response done'.split()


def read(p):
    with p.open(newline='') as f:
        rows=[{k:int(v) for k,v in row.items()} for row in csv.DictReader(f)]
    ids={row['id']:row for row in rows}
    assert len(ids)==len(rows) and set(ids)==set(range(1,len(ids)+1))
    return ids


def check(folder):
    receipt=json.loads((folder/'run.json').read_text())
    assert receipt['status']=='completed' and receipt['exit_code']==0
    remaining={p.relative_to(folder).as_posix() for p in (folder/'raw').rglob('*') if p.is_file()}
    for line in (folder/'SHA256SUMS').read_text().splitlines():
        sha,file=line.split('  ',1)
        remaining.remove(file)
        with (folder/file).open('rb') as src:
            assert hashlib.file_digest(src,'sha256').hexdigest()==sha
    assert not remaining
    assert set(receipt['results'])=={p.name for p in (folder/'raw').iterdir() if p.is_dir()}
    records=[]
    for name,result in sorted(receipt['results'].items()):
        base=folder/'raw'/name
        assert result['status']=='pass' and not result['other_differences']
        a,b=read(base/'reference.csv'),read(base/'candidate/trace.csv')
        assert set(a)==set(b)
        assert all(a[i]['page']==b[i]['page'] for i in a)
        with gzip.open(base/'input.tsv.gz','rt') as src:
            assert [tuple(map(int,line.split())) for line in src]==[
                (a[i]['page'],0,64,a[i]['offer']) for i in range(1,len(a)+1)]
        errors={k:sum(a[i][k]!=b[i][k] for i in a) for k in FIELDS+['axi']}
        nbad=sum(a[i]!=b[i] for i in a)
        assert not nbad and nbad==result['wrong_pages']
        for k,v in errors.items():
            assert v==result['differences'].get(k,0)
        stats=json.loads((base/'candidate/stats.json').read_text())
        assert stats['pages']==len(b) and stats['drained'] and stats['delivered']==len(b)
        issued=[r for r in b.values() if r['sense']]
        assert len(issued)==stats['senses'] and len(b)-len(issued)==stats['cache_hits']
        assert sum(r['handoff']-r['offer'] for r in b.values())==stats['host_wait_ps']
        assert sum(r['sense']-r['accepted'] for r in issued)==stats['bank_wait_ps']
        assert sum(r['egress']-r['decode'] for r in b.values())==stats['egress_wait_ps']
        assert sum(r['response']-r['egress'] for r in b.values())==stats['response_wait_ps']
        with (base/'candidate/groups.csv').open(newline='') as f:
            group,=({k:int(v) for k,v in item.items()} for item in csv.DictReader(f))
        start=group['publish']
        assert group['first']==start and group['last']==start+3000*(len(a)-1)
        assert group['slots']==1 and group['live']==0 and group['pages']==len(a)
        assert all(a[i]['offer']==(start+3000*(i-1)+2)//3 for i in a)
        if name=='tie':
            assert a[1]['finish']==a[2035]['accepted']==a[2]['sense']
            assert a[2035]['sense']==a[2]['finish'] and a[2036]['sense']==0
        sink=peak_sink=0
        ack=[]
        for t in sorted(r['done'] for r in a.values()):
            # Hardware completions precede a simultaneous sink ACK.
            peak_sink=max(peak_sink,len(ack)+1-bisect.bisect_left(ack,t*3))
            sink=max(sink,t*3)+4096
            ack.append(sink)
        assert sink==stats['wall_ticks'] and 4096*len(b)==stats['rx_ticks']
        # ACKs release the SQ credit before a simultaneous external offer.
        peak_qd=max(i+1-bisect.bisect_right(ack,start+3000*i) for i in range(len(a)))
        assert stats['peak_qd']==peak_qd and stats['peak_sink']==peak_sink
        assert all(group[key]==sink for key in ('ready','start','core','done','end'))
        assert group['wait']==sink-start and group['overlap']==0
        records.append(dict(name=name,pages=len(a),mismatched_pages=nbad,AXI_mismatches=errors['axi'],
                            timestamp_mismatches=sum(errors[k] for k in FIELDS),
                            hits=result['hits'],peak_ID=result['peak_port'],
                            peak_ingress=result['peak_ingress'],peak_egress=result['peak_egress'],
                            peak_qd=peak_qd,peak_sink=peak_sink,
                            joint_times=result['simultaneous_accept_finish'],same_time_returns=result['simultaneous_delivery'],
                            last_ps=max(r['done'] for r in a.values()),sink_end_ticks=sink,status=result['status']))
    out=csv.DictWriter(sys.stdout,fieldnames=list(records[0]),lineterminator='\n')
    out.writeheader()
    out.writerows(records)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    check(Path(sys.argv[1]))

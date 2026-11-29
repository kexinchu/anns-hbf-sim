"""Causal-trace response reference, no production scheduler calls.

Scope: normal fixed-size reads, accepted-order priority, one server/channel.
Readiness before each arbitration is given by trace order, including event rounds
at the same picosecond. Earliest legal service time and selection are computed
from pending readiness and previous serialization, not the observed issue time.
This checks trace consistency, not independently simulated readiness or hardware.
"""
import collections


def predict(rows, serialization_ps):
    assert type(serialization_ps) is int and serialization_ps>0
    accepted={};pending=collections.defaultdict(dict);free={};answer=collections.defaultdict(list)
    seen=set();last=-1
    for ordinal,r in enumerate(rows):
        t=r['ps'];ch=r['channel'];key=ch,r['id']
        assert type(t) is int and t>=last,'event order';last=t
        if r['action']=='accepted':
            assert key not in accepted;accepted[key]=ordinal
        elif r['action']=='egress-ready':
            assert key in accepted and key not in seen
            seen.add(key);pending[ch][r['id']]=(accepted[key],t)
        elif r['action']=='response-issue':
            assert pending[ch],'issue without ready command'
            identity=min(pending[ch],key=lambda i:pending[ch][i][0])
            earliest=max(free.get(ch,0),min(v[1] for v in pending[ch].values()))
            assert (t,r['id'])==(earliest,identity),'response selection or idle bubble differs from reference'
            del pending[ch][identity];answer[ch].append((earliest,identity));free[ch]=earliest+serialization_ps
    assert not any(pending.values()),'undelivered ready commands'
    assert sum(map(len,answer.values()))==len(seen)
    return dict(answer)

"""Offline work-conserving accepted-order response reference.

Scope: normal read-only trace, no resets/retries, one serialization server/channel.
At equal time this reference admits all egress arrivals before arbitration; callers
must establish that this tie convention matches their fixture, not all EventLab runs.
"""
import collections,heapq


def predict(rows, serialization_ps):
    assert type(serialization_ps) is int and serialization_ps>0
    accepted={};ready=collections.defaultdict(list);observed=collections.defaultdict(list)
    for ordinal,r in enumerate(rows):
        key=r['channel'],r['id']
        if r['action']=='accepted':
            assert key not in accepted;accepted[key]=ordinal
        elif r['action']=='egress-ready':
            assert key in accepted
            ready[r['channel']].append((r['ps'],accepted[key],r['id']))
        elif r['action']=='response-issue':observed[r['channel']].append((r['ps'],r['id']))
    assert set(ready)==set(observed)
    answer={}
    for ch,arrivals in ready.items():
        assert len({r[2] for r in arrivals})==len(arrivals)
        arrivals.sort();j=0;t=0;pending=[];expected=[]
        while j<len(arrivals) or pending:
            if not pending:t=max(t,arrivals[j][0])
            while j<len(arrivals) and arrivals[j][0]<=t:
                at,rank,identity=arrivals[j];heapq.heappush(pending,(rank,identity));j+=1
            _,identity=heapq.heappop(pending)
            expected.append((t,identity));t+=serialization_ps
        assert expected==observed[ch], 'response selection or idle bubble differs from reference'
        answer[ch]=expected
    return answer

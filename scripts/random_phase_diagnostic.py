"""Read-parent phase accounting, not a queue-cause or hardware timing oracle.

Accepts the frozen no-same-page-overlap fixture. Ownership is assigned by a
per-page chronological cursor, independently of the existing brute-force audit.
"""
import bisect, collections


def phases(rows, addresses, sense_ps=2720000):
    req = [r for r in rows if r['kind'] == 'request']
    assert len(req) == len(addresses)
    by = {r['id']-10000:r for r in req}
    assert set(by) == set(range(len(addresses)))
    pages = collections.defaultdict(list)
    for i, address in enumerate(addresses):
        assert type(address) is int and address >= 0 and address % 4096 == 0
        p = address // 4096
        key = ((p % 16)*64 + ((p//256)%4)*16 + (p//16)%16, p//1024)
        r = by[i]
        assert type(r['submit_ps']) is int and type(r['complete_ps']) is int
        assert 0 <= r['submit_ps'] < r['complete_ps']
        pages[key].append((r['submit_ps'], r['complete_ps'], i))
    for entries in pages.values():
        entries.sort()
        assert all(a[1] < b[0] for a,b in zip(entries,entries[1:])), 'ambiguous page overlap/boundary'
    starts = {key:[e[0] for e in entries] for key,entries in pages.items()}
    active = {}; owned = {}; bank_live = set(); seen = set()
    for r in rows:
        if r['kind'] != 'sense': continue
        key = r['bank'],r['page']; t=r['ps']; sid=r['id']
        if r['action'] == 'sense-issue':
            assert sid not in seen and r['bank'] not in bank_live
            seen.add(sid);bank_live.add(r['bank'])
            assert key in pages, 'sense for untouched page'
            j=bisect.bisect_right(starts[key],t)-1
            assert j>=0
            a,b,i=pages[key][j]
            assert a<=t<b and i not in owned, 'missing/duplicate sense owner'
            owned[i]=[t,None];active[sid]=(key,i,t)
        else:
            assert r['action']=='sense-finish' and sid in active
            expected,i,start=active.pop(sid)
            assert expected==key and t-start==sense_ps
            assert t<=by[i]['complete_ps'], 'sense ends after parent'
            owned[i][1]=t;bank_live.remove(r['bank'])
    assert not active and not bank_live
    result=[]
    for i in range(len(addresses)):
        r=by[i];duration=r['complete_ps']-r['submit_ps']
        if i in owned:
            a,b=owned[i];pre=a-r['submit_ps'];post=r['complete_ps']-b
            assert pre>=0 and post>=0 and pre+sense_ps+post==duration
            result.append({'index':i,'miss':True,'latency_ps':duration,'pre_sense_ps':pre,'sense_ps':sense_ps,'post_sense_ps':post})
        else:
            result.append({'index':i,'miss':False,'latency_ps':duration})
    return result


def summarize(items, count=3072, rounds=8):
    assert len(items)>=count*rounds
    out=[]
    for n in range(rounds):
        cohort=items[n*count:(n+1)*count];miss=[r for r in cohort if r['miss']]
        row={'submission_round':n+1,'parents':len(cohort),'misses':len(miss),'sense_free':len(cohort)-len(miss)}
        row['latency_sum_ps']=sum(r['latency_ps'] for r in cohort)
        row['sense_free_latency_sum_ps']=sum(r['latency_ps'] for r in cohort if not r['miss'])
        for k in ('pre_sense_ps','sense_ps','post_sense_ps'):row[k]=sum(r[k] for r in miss)
        assert row['latency_sum_ps']==sum(row[k] for k in ('sense_free_latency_sum_ps','pre_sense_ps','sense_ps','post_sense_ps'))
        out.append(row)
    return out

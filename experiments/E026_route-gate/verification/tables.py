"""T076. Check gate arithmetic and projections from independently verified rows."""
from independent_route import *
from common import same
def load(r,p):
    return rows(guard(E/'results'/r/'raw'/p))
rt=load('route-001','summary.csv')+load('tighten-001','summary.csv')
by={(r['mode'],r.get('cut','improvement'),r['cohort']):r for r in rt}
g=rows(E/'analysis/gates.csv')
assert len(g)==len(by)==63
for r in g:
    m,k,c=[r[x] for x in ('mode','cut','cohort')]
    a=by[m,k,c];b=by['base','off',c]
    n=int(a['queries']);p=int(b['pages']);t=int(a['triggered']);tight='whole' in a
    s=int(a['saved_pages']) if tight else p-int(a['pages'])
    v=int(a['records']) if tight else int(b['records'])-int(a['records'])
    same(r,queries=n,triggered=t,bypass_pct=100*(n-t)/n,batches_with_work=int(a['batches' if tight else 'active_batches']),
         original_pages=p,saved_pages=s,saved_pct=100*s/p,saved_q=s/n,saved_records=v,dropped_lists=int(a['whole' if tight else 'dropped_lists']))
for src,fn,dst in [('oracle-001','summary.csv','prefix.csv'),('oracle-002','ceiling.csv','thresholds.csv')]:
    assert rows(E/'analysis'/dst)==[r for r in load(src,fn) if r['cohort']=='ordinary' and r['pass_id']=='both']
print('PASS 63 gate rows and ordinary prefix and threshold tables')

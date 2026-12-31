"""Logical synopsis footprint and arithmetic. No assumptions about cache or bus transactions."""
from common import *
z=np.load(V/'independent.npz')
totals=z['stats'].sum((0,1))
out=[]
for ci,cohort in enumerate(['all','ordinary','zero']):
    n=[2048,2044,4][ci]
    page,unique,refs,span,qp,qr,sq,sl,cross,hqp=map(int,totals[0,ci])
    for i,size in [(2,192),(3,224)]:
        saved=span-int(totals[i,ci,3])
        tests=qp*(1 if i==2 else 4)
        row=dict(cohort=cohort,mode=modes[i],queries=n,physical_pages=page,logical_query_pages=qp,
                 records=refs,query_rows=qr,mean_queries=qp/page,mean_rows=unique/page,
                 shared_queries_pct=sq/page*100,shared_lists_pct=sl/page*100,
                 gpu_predicates=tests,tests_per_posting=tests/refs,
                 synopsis_kib_q=page*size/n/1024,saved_span_kib_q=saved/n,
                 synopsis_to_saved=page*size/(saved*1024),synopsis_to_rowcode=page*size/(refs*56))
        print(cohort,modes[i],*[round(row[k],5) for k in ('mean_queries','mean_rows','tests_per_posting','synopsis_to_saved')])
        out.append(row)
p=V/'logical.csv'
if '--write' in sys.argv:
    with p.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
else:assert rows(p)==[{k:str(v) for k,v in r.items()} for r in out]

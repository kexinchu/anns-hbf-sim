from pathlib import Path
import gzip,json
ROOT=Path(__file__).resolve().parent
records=json.load(gzip.open(ROOT/'validation_causal.json.gz','rt'))
rows=[]
for k in [1,2,4,8]:
    count=dict(predicted=0,next_reused=0,eventual_reused=0,next_demand=0,next_parent_known=0,stages=0,all_next_covered=0,nonempty_next=0)
    for q in records:
        future=set()
        for t in range(len(q['demands'])-2,-1,-1):
            nextd=set(q['demands'][t+1]);future.update(nextd)
            pred={v for group in q['predictions'][t][:k] for v in group}
            count['predicted']+=len(pred);count['next_reused']+=len(pred&nextd);count['eventual_reused']+=len(pred&future);count['next_demand']+=len(nextd)
            count['next_parent_known']+=q['parents'][t+1] in q['queue'][t][:k];count['stages']+=1
            if nextd:count['nonempty_next']+=1;count['all_next_covered']+=nextd<=pred
    rows.append(dict(k=k,**count,next_vector_coverage=count['next_reused']/count['next_demand'],eventual_precision=count['eventual_reused']/count['predicted'],next_precision=count['next_reused']/count['predicted'],parent_prediction_fraction=count['next_parent_known']/count['stages'],full_next_vector_fraction=count['all_next_covered']/count['nonempty_next']))
(ROOT/'causal_validation_diagnosis.json').write_text(json.dumps(rows,indent=2))
print(json.dumps(rows,indent=2))
import numpy as np
S=ROOT.parent/'hnsw-layout-generalization'
page_rows=[]
for layout in ['gorder4096_strict','porder4096_strict']:
    pages=np.load(S/'layouts'/f'{layout}.npy')//8
    for quartile in range(4):
        for k in [1,2,4,8]:
            c=dict(predicted_pages=0,next_covered_pages=0,next_pages=0,all_next_covered=0,nonempty_next=0,parent_known=0,stages=0)
            for q in records:
                n=len(q['demands'])-1
                for t in range(n):
                    if min(3,4*t//n)!=quartile:continue
                    nextp=set(pages[q['demands'][t+1]].tolist())
                    pred={int(pages[v]) for group in q['predictions'][t][:k] for v in group}
                    c['predicted_pages']+=len(pred);c['next_covered_pages']+=len(pred&nextp);c['next_pages']+=len(nextp)
                    c['parent_known']+=q['parents'][t+1] in q['queue'][t][:k];c['stages']+=1
                    if nextp:c['nonempty_next']+=1;c['all_next_covered']+=nextp<=pred
            page_rows.append(dict(layout=layout,quartile=quartile+1,k=k,**c,next_page_coverage=c['next_covered_pages']/c['next_pages'],parent_known_fraction=c['parent_known']/c['stages'],all_next_page_fraction=c['all_next_covered']/c['nonempty_next']))
(ROOT/'causal_validation_pages.json').write_text(json.dumps(page_rows,indent=2))
for layout in ['gorder4096_strict','porder4096_strict']:
 for k in [1,8]:
    r=[v for v in page_rows if v['layout']==layout and v['k']==k]
    print(layout,k,'quartile_parent',[round(v['parent_known_fraction'],4) for v in r],'page_coverage',[round(v['next_page_coverage'],4) for v in r],'aggregate',sum(v['next_covered_pages'] for v in r)/sum(v['next_pages'] for v in r))

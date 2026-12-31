"""Check each winner's logical reassignment against ascending issue order and isolated CQ."""
import csv,json
from pathlib import Path
import numpy as np
E=Path(__file__).resolve().parents[1]
raw=lambda k:E/'results'/(k+'-001')/'raw'
groups=json.loads((raw('refs')/'summary.json').read_text())['groups']
summary=[]
with (E/'analysis/ordering.csv').open('w') as file:
    for r in csv.DictReader((raw('audit')/'grid.csv').open()):
        B=r['b'];g=int(r['grain_mib'])*256
        for b in groups[B]['batches']:
            k=f"{B}_{b['i']}.i32"
            observed,isolated,count=(np.fromfile(raw(name)/k,'i4') for name in ['audit','order','refs'])
            n=b['n'];assert n==len(observed)==len(isolated)==len(count)
            seq=np.arange(n,dtype='i4')//g
            rank=np.full(n,-1,'i4');rank[observed]=seq
            ref=np.full(n,-1,'i4');ref[isolated]=seq
            assert min(rank.min(),ref.min())>=0
            mask=seq!=rank
            row=dict(b=B,rep=b['rep'],lo=b['lo'],row=b['i'],grain_pages=g,pages=n,records=b['records'],
             earlier=int((seq>rank).sum()),later=int((seq<rank).sum()),crossed=int(mask.sum()),
             crossed_records=int(count[mask].sum()),vs_isolated=int((ref!=rank).sum()))
            assert row['earlier']==row['later'] and seq.max()<=1
            if not summary:
                writer=csv.DictWriter(file,fieldnames=row.keys());writer.writeheader()
            writer.writerow(row);summary.append(row)
        a=[x for x in summary if x['b']==B]
        s=lambda t:sum(x[t] for x in a)
        print(B,s('crossed'),s('crossed')/s('pages'),s('crossed_records'),s('crossed_records')/s('records'),s('earlier')/len(a),s('vs_isolated'))

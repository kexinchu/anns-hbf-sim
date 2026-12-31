"""T069. Post-hoc descriptive sensitivity only. The benchmark retains every query."""
from common import *
from collections import defaultdict
def check(ref,save):
    q=(np.load(A/'oracle.npz')['seed'][:,9]>>32).astype('u4').view('f4')
    print('changed original routing thresholds',np.flatnonzero(q[:1024]!=q[1024:]))
    zero=(q.reshape(32,64)==0).any(axis=1)
    nonzero=~zero
    assert zero.sum()==4 and np.array_equal(np.flatnonzero(zero),[7,14,23,30])
    print('query IDs with zero tenth initial distance',np.where(q[:1024]==0)[0])
    stats=defaultdict(lambda:np.zeros((32,2),'i8'))
    for v in rows(guard(ref/'counts.csv')):
        stats[v['layout'],int(v['p'])][int(v['b'])]+=[int(v['orig_pages']),int(v['pages'])]
    summary=[]
    for k,v in sorted(stats.items()):
        if not k[1]:continue
        n=v[:,0];saved=n-v[:,1]
        # Pool each pair of repeated observations. There are 16 unique query batches.
        paired=np.array([saved.reshape(2,16).sum(0),n.reshape(2,16).sum(0)])
        assert paired[0].argmax()==14
        row=dict(layout=k[0],p=k[1],saved=int(saved.sum()),save_pct=100*saved.sum()/n.sum(),
            median_pair_pct=np.median(100*paired[0]/paired[1]),top_pair_pct=100*paired[0].max()/saved.sum(),
            zero_threshold_pairs_pct=100*saved[zero].sum()/saved.sum(),
            nonzero_pairs_save_pct=100*saved[nonzero].sum()/n[nonzero].sum())
        summary.append(row)
        if k==('new',1):print(row)
    if save:
        with (V/'skew.csv').open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    else:assert rows(V/'skew.csv')==[{k:str(x) for k,x in v.items()} for v in summary]
if __name__=='__main__':check(raw(sys.argv[1]),'--write' in sys.argv[2:])

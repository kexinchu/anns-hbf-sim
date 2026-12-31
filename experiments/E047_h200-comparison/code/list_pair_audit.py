"""Audit the isolated 2 × 3 repeat control and provide a separate CUPTI re-price."""
from list_common import *
from list_sensitivity import observed,table,fit
from list_audit import audit
def app(z):
    return sum(z[stage+'_us'].sum() for stage in ['pre','overlap','post'])/1e3
if __name__=='__main__':
    out=Path(sys.argv[1]);(out/'traces').mkdir()
    prof=E/'results/lists-profile-001/raw';obs=observed(prof)
    src=E/'results'/sys.argv[2]
    audit_rows=audit(src);table(out/'audit.csv',audit_rows)
    pairs=[];ns=[]
    for f in sorted((src/'raw/traces').glob('*.npz')):
        with np.load(f) as z:v=dict(z)
        B=int(v['B']);values=[]
        old=E/f'results/lists-spann-001/raw/traces/{f.name}'
        if not old.exists():old=E/f'results/lists-boundary-cal-001/raw/traces/{f.name}'
        with np.load(old) as z:
            for name in ['spans','batch','cuts','answers','useful_bytes','scored_n','private_bytes']:
                assert np.array_equal(z[name],v[name])
            prev=app(z)
        for j in [1,2]:
            with np.load(src/f'raw/repeat{j}/traces'/f.name) as z:
                assert np.array_equal(z['answers'],v['answers'])
                for col,raw in [('scores','paired_score'),('route','paired_route')]:
                    assert np.array_equal(z[col],np.median(v[raw][:,j-1],axis=1))
                    assert np.array_equal(v[col],np.median(v[raw],axis=(1,2)))
                values.append(app(z))
        obs_B=[x for x in obs if x['method']=='spann' and x['B']==B]
        ns.append(fit(out,'spann',B,f,obs_B))
        pairs.append(dict(B=B,old_app_ms=prev,repeat1_ms=values[0],repeat2_ms=values[1],
                  app_ms=app(v),spread_pct=100*(max(values)/min(values)-1),nsys_ms=ns[-1]['nsys_ms'],
                  pre_ms=v['pre_us'].sum()/1e3,post_ms=v['post_us'].sum()/1e3,
                  unscaled_ms=(v['pre_host_us'].sum()+v['post_host_us'].sum())/1e3))
    assert len(pairs)==8
    table(out/'pairs.csv',sorted(pairs,key=lambda p:p['B']))
    table(out/'summary.csv',ns)
    # Exclude short tails when comparing throughput before/after the longest
    # fixture pauses. Detect clock/load drift independently of repeat spread.
    drift=[]
    for f in sorted((src/'raw/traces').glob('*.npz')):
        with np.load(f) as z:
            B=int(z['B']);full=z['batch_size']==B;endpoints=np.cumsum(z['batch_size'])
            p=z['pre_us'];s=z['post_us']*1e3/z['scored_n'];unscaled=(z['pre_host_us']+z['post_host_us'])
            a=full&(endpoints<=512);b=full&(endpoints>512)
            row=dict(B=B,n_early=int(a.sum()),n_late=int(b.sum()))
            for tag,data in [('route_us',p),('score_ns_per_row',s),('host_us',unscaled)]:
                row['early_'+tag]=np.median(data[a]);row['late_'+tag]=np.median(data[b])
                row['late_over_early_'+tag]=row['late_'+tag]/row['early_'+tag]
            drift.append(row)
    table(out/'drift.csv',sorted(drift,key=lambda p:p['B']))

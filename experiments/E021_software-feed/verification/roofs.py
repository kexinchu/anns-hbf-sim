"""A software-service roof ignores all page waits and writes, not serial GPU work."""
from reprice import *
def thresholds():
    z=np.load(E18/'pieces.npz')
    for sample in [1,2]:
        f=project(f'gpu-{sample:03}',f'profile-{sample:03}')
        for path in ('legacy','full','span'):
            for group in (512,1024,1536,2048):
                a=z[f'geometric_64_{group}']
                for rep in (0,1,2):
                    js=np.arange(32) if rep==2 else np.arange(rep*16,rep*16+16)
                    part=a[np.isin(a[:,0],labels[js])]
                    target=d[labels[js],21].sum()*1024/1.e6/len(js)
                    t={k:1000*np.mean([f[j,path][k] for j in js]) for k in ('host','device','proj','cagra','wall','overlap')}
                    prep=1000*part[part[:,1]==0,3].mean()+10
                    score=1000*part[:,[6,7,9]].sum()/len(js)
                    floor=t['proj']+prep+score
                    yield dict(sample=sample,path=path,mib=group,rep=rep if rep<2 else 'both',**t,
                               prep_window=prep,score_control=score,floor_us=floor,
                               roof_gbs=target*1000/floor,limit_us=target,wait_write_budget_us=target-floor)
if __name__=='__main__':
    x=list(thresholds())
    w=csv.DictWriter(sys.stdout,fieldnames=x[0],lineterminator='\n')
    w.writeheader();w.writerows(x)

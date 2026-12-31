"""Paired cross-period control for B8/B16 RUMMY.
Merge the off-clock physical fixture schedule only. Every scoring group is run
on its own newly transferred FP16 pages with the original per-query mask.
"""
from list_shapes import *
import list_private as P
R=P.R

def main(root):
    R.out=root;R.begin=R.ns();R.RBS=[8,16];R.initialize()
    R.s.buffers[1]=R.s.buffers[0]
    P.timers={}
    runs={}
    original=R.plan
    runs[1]=R.prepare()
    R.plan=P.plan
    R.source=lambda m,b:layout_rummy(b,parent(m,b))
    runs[0]=R.prepare()
    tasks=[];items={};res={}
    for b in R.RBS:
        n=sum(len(runs[k][2][b][1]['elapsed']) for k in (0,1))
        res[b]=(None,dict(elapsed=np.zeros((n,4))))
    for mode in (0,1):
        tt,its,zz=runs[mode]
        for (b,j),v in its.items():
            items[b,j+mode*(1024//b)]=v
        for row,end,b,j,idx,k,*tail in tt:
            if mode:j+=1024//b;idx+=len(runs[0][2][b][1]['elapsed'])
            tasks.append((row,end,b,j,idx,k,*tail))
    R.s.queries=np.concatenate([R.s.queries,R.s.queries])
    print('interleaved',len(tasks),'real groups',flush=True)
    R.scans(sorted(tasks),items,res)
    metrics=[]
    for mode in (0,1):
        tt,its,zz=runs[mode];lv='L'+str(mode)
        for b in R.RBS:
            arr=zz[b][1]['elapsed'];idx=0 if mode==0 else len(runs[0][2][b][1]['elapsed'])
            arr[:]=res[b][1]['elapsed'][idx:idx+len(arr)]
            assert np.all(arr>0)
        R.out=root/lv;(R.out/'traces').mkdir(parents=True)
        R.finish(its,zz)
        for b in R.RBS:
            key=f'rummy_b{b}_{lv}'
            with np.load(R.out/'traces'/f'rummy_b{b}.npz') as f:z=dict(f)
            src='list-base-001' if mode else 'list-mid-001'
            d=X/'results'/src/'raw/traces'/(key+'.npz')
            with np.load(d) as f:base=dict(f)
            for name in ['spans','cuts','list_cuts','scored_n','batch','useful_bytes','answer_sha']:
                np.testing.assert_array_equal(z[name],base[name])
            for name in ['parent_file','parent_sha']:z[name]=base[name]
            p=serialize(z,lv)
            old=(base['pre_us']+base['post_us']).sum()
            app=(p['pre_us']+p['post_us']).sum()
            clk='clock-base-001' if mode else 'clock-rlow-001'
            f=X/'results'/clk/'raw'/(key+'.json')
            j=json.loads(f.read_text())
            assert j['nominal']==j['gpu']
            old_qps=1024*3e12/j['wall']
            new_qps=1024*3e12/(j['wall']+(app-old)*3e6)
            metrics.append(dict(B=b,level=lv,old_app_ms=old/1e3,paired_app_ms=app/1e3,
                original_qps=old_qps,paired_qps=new_qps,change_pct=(new_qps/old_qps-1)*100,
                original_trace=sha(d),original_clock=sha(f)))
            print(key,old_qps,new_qps,flush=True)
    with (root/'paired.csv').open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(metrics[0]));w.writeheader();w.writerows(metrics)
if __name__=='__main__':main(Path(sys.argv[1]))

from record import *
import csv,numpy as np
U=ROOT/'experiments/E046_motivation-sg3'
def save(p,rows):
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
def analyze(h,w,d):
    t=d['wall'];B=h['B'];n=h['npages'];nb=h['nb'];a=np.array(d['batches'])
    assert n==d['pages']==d['hits']+d['sense'] and d['rx']==n*4096 and d['wire_sum_ps']==n*21334
    assert d['gpu']>=d['nominal'] and t==max(a[:,1]) and d['peak_qd']<=20000
    assert len(a)==nb and np.sum(a[:,0]==0)==w and np.all(a[:,0]<a[:,1])
    assert np.array_equal(a[w:,0],np.sort(a[:,1])[:nb-w])
    assert d['wire_any_ps']*3<=t and d['wire_any_ps']*16>=d['wire_sum_ps']
    end=np.repeat((a[:,1]-a[:,0])/3e9,B)[:1024]
    return dict(qps=1024*3e12/t,mean_ms=end.mean(),p99_ms=np.quantile(end,.99,method='higher'),interval_ms=t/3e9/nb,
         useful_GBs=h['useful']*3000/t,wire_GBs=n*4096*3000/t,long_GBs=h['long_bytes']*3000/t,
         any_pct=d['wire_any_ps']*300/t,channel_pct=d['wire_sum_ps']*300/16/t,channels_when_active=d['wire_sum_ps']/d['wire_any_ps'],
         gpu_and_control_pct=d['gpu']*100/t,rx_pct=d['rx']*100/t,inflight_pct=d['live_time']*100/t,peak_qd=d['peak_qd'],
         no_wait_qps=1024*3e12/d['nominal'],wall_ms=t/3e9,gpu_ms=d['gpu']/3e9,contention_ms=(d['gpu']-d['nominal'])/3e9,
         any_ms=d['wire_any_ps']/1e9,exposed_ms=(t-d['gpu'])/3e9,ack_hash=d['ack_hash'],hits=d['hits'])
def rows(rid):
    o=E/'results'/rid/'raw'
    for r in json.loads((o/'manifest.json').read_text()):
        h=json.loads((o/(r['name']+'.json')).read_text())
        v=dict(method=h['method'],B=h['B'],W=r['W'],status=r['invalid'],recall=h['recall'],vram_GiB=r['vram']/2**30,
               pages_q=h['npages']/1024,rounds_batch=h['rounds']/h['nb'],useful_Bq=h['useful']/1024,
               codes_Bq=h['long_bytes']/1024,ftl_us_batch=(h['sq_us']+h['cq_us'])/h['nb'],
               host_us_batch=sum(h[s+'_host_us'] for s in ['pre','overlap','post'])/h['nb'],run=rid,label=r['label'])
        if not r['invalid']:
            d=json.loads((o/(r['label']+'.json')).read_text())
            v.update(analyze(h,r['W'],d));v['status']='pass' if v['mean_ms']<=10 else 'latency'
        yield v
def ref():
    old=next(r for r in csv.DictReader((U/'analysis/main/all.csv').open()) if r['config']=='w2s2' and r['basis']=='B64')
    sums=[];lat=[]
    for rep in [0,1]:
        raw=E/'results/anchor-001/raw'/f'r{rep}'
        sums.append(json.loads((raw/'stats.json').read_text()))
        groups=list(csv.DictReader((raw/'groups.csv').open()))
        for j in range(0,len(groups),2):lat.append((int(groups[j+1]['end'])-int(groups[j]['admit']))/3e9)
    total=lambda k:sum(d[k] for d in sums)
    t=total('wall_ticks')
    assert total('pages')==2*11559448
    val=dict(qps=2048*3e12/t,mean_ms=np.mean(lat),any_pct=300*total('wire_any_ps')/t,channel_pct=300*total('link_busy_ps')/16/t,
        useful_GBs=44700344*2048*3000/t,wire_GBs=total('pages')*4096*3000/t,pages_q=total('pages')/2048)
    for k,v in val.items(): assert abs(v-float(old[k]))<1e-7,(k,v,old[k])
    return dict(method='strong',B=64,W=2,status='reference',recall=9742/10240,run='anchor-001',vram_GiB=6540034048/2**30,
        useful_Bq=44700344,rounds_batch=2,channels_when_active=total('link_busy_ps')/total('wire_any_ps'),p99_ms=np.quantile(lat,.99,method='higher'),**val)
def main():
    dest=Path(sys.argv[1]);dest.mkdir(exist_ok=True,parents=True)
    bykey={}; initial=[]
    for rid in sys.argv[2:]:
        for r in rows(rid):
            old=bykey.get(r['label'])
            if old is not None:
                assert rid.startswith('sweep-pair') and r['method']=='spann'
                for k in ('vram_GiB','pages_q','rounds_batch','useful_Bq','recall'):assert old[k]==r[k],(k,old[k],r[k])
                initial.append(old)
            bykey[r['label']]=r
    if initial:save(dest/'initial_pairs.csv',initial)
    allr=sorted(bykey.values(),key=lambda r:(r['method'],r['B'],r['W']))
    assert len({r['label'] for r in allr})==len(allr)
    save(dest/'grid.csv',allr)
    for cond,name in [(lambda r:r['status']=='pass','best'),(lambda r:'qps' in r,'unconstrained'),(lambda r:(r['B'],r['W'])==(4,1),'b4w1'),(lambda r:(r['B'],r['W'])==(64,2),'b64w2')]:
        select=[]
        for m in sorted(set(r['method'] for r in allr)):
            choices=[r for r in allr if cond(r) and r['method']==m]
            if choices:select.append(max(choices,key=lambda r:r.get('qps',-1)))
        select.sort(key=lambda r:-r.get('qps',0))
        save(dest/(name+'.csv'),select)
        print(name,[(r['label'],*[round(r.get(k,0),3) for k in ['qps','mean_ms','useful_GBs','any_pct']]) for r in select])
    save(dest/'strong.csv',[ref()])
if __name__=='__main__':main()

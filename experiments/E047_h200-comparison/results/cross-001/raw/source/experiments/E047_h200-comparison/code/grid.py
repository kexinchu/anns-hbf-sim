"""Build replay inputs and sweep independent method/B/W points on one shared clock per point."""
from record import *
import numpy as np,concurrent.futures as cf,time
U=ROOT/'experiments/E046_motivation-sg3'
prices=U/'results/price-002/raw/prices.json'
p=json.loads(prices.read_text());sizes=np.array([x['n'] for x in p])
def price(n,name):
    local=np.array([np.median(z[name]) for z in p])
    # Control-sized kernels retain the small grid floor. Charge measured bytes as well.
    ratio=np.clip((67/14.56128)*24/132*np.minimum((sizes+255)//256,132)/np.minimum((sizes+255)//256,24),1,67/14.56128)
    cost=np.minimum(local,np.maximum(1,local/ratio))
    rem=n%524288
    return n//524288*cost[-1]+(rem!=0)*np.interp(rem,sizes,cost)
def data(raw,f,sqrun):
    with np.load(f) as z:d=dict(z)
    B=int(d['B']);m=str(d['method']); name=f.stem
    c=d['cuts'].astype(np.int64);n=np.diff(c);batch=d['batch']; nb=len(d['useful_bytes'])
    assert n.min()>=0 and c[0]==0 and np.array_equal(np.unique(batch),np.arange(nb)) and nb==(1023+B)//B
    assert .95<=float(d['recall'])<=.953 and name==f'{m}_b{B}'
    ref=E/'results'/sqrun/'raw'/(name+'.json')
    record=json.loads(ref.read_text())
    path=ROOT/record['path']
    assert sha(path)==record['packed'] and hashlib.sha256(c.tobytes()).hexdigest()==record['cuts']
    orig=ROOT/record['source']; assert sha(orig)==record['source_sha']
    with np.load(orig) as z:
        for key in ['batch','cuts','spans' if 'spans' in d else 'pages']:assert np.array_equal(z[key],d[key])
    sq=price(n,'sq');cq=price(n,'cq')
    hdr=dict(name=name,method=m,B=B,nb=nb,source=rel(f),source_sha=sha(f),price_sha=sha(prices),sq_input=rel(ref),sq_sha=sha(ref),packed=record['packed'],sq_file=rel(path),
             recall=float(d['recall']),rounds=len(n),npages=int(c[-1]),useful=int(d['useful_bytes'].sum()),long_bytes=int(n[np.r_[True,np.diff(batch)!=0]].sum())*4096 if m in ('ivf','fusion') else 0,
             shared=int(d['shared_bytes']),private=int(d['private_bytes']),sqcq=32*int(n.max()),sq_us=float(sq.sum()),cq_us=float(cq.sum()))
    assert hdr['useful']<=int(c[-1])*4096
    fields=[n,batch]
    for stage,ftl in zip(['pre','overlap','post'],[sq,0,cq]):
        host=d.get(stage+'_host_us',np.zeros(len(n)));by=d[stage+'_bytes'];t=d[stage+'_us']
        hdr[stage+'_us']=float(t.sum());hdr[stage+'_host_us']=float(host.sum())
        assert np.all((t>=0)&(by>=0)&(host>=0)&np.isfinite(t))
        for bw in [4.8e6,1.8e6]:
            fields.append(np.rint((np.maximum(t,host+by/bw)+ftl)*3e6).astype(np.int64))
    tab=raw/(name+'.txt');np.savetxt(tab,np.column_stack(fields),fmt='%d')
    hdr.update(table_sha=sha(tab))
    (raw/(name+'.json')).write_text(json.dumps(hdr,indent=2))
    return hdr
def main():
    out=Path(sys.argv[1]);exe=E/'results'/sys.argv[2]/'raw/replay'
    jobs=[];manifest=[];Ws=list(map(int,sys.argv[3].split(',')))
    print('executable',exe,sha(exe),flush=True)
    for spec in sys.argv[4:]:
        src,sq,pattern=spec.split(':')
        files=list((E/'results'/src/'raw/traces').glob(pattern+'.npz'));assert files
        for f in files:
            h=data(out,f,sq)
            for w in Ws:
                n=h['shared']+w*(h['private']+h['sqcq'])
                label=h['name']+'_w'+str(w)
                reason='vram' if n>7*2**30 else 'window' if w>h['nb'] else ''
                manifest.append(dict(name=h['name'],W=w,vram=n,label=label,invalid=reason))
                if not reason:
                    jobs.append((h['npages'],label,[str(exe),str(out/(h['name']+'.txt')),h['sq_file'],str(w),'fast']))
    assert len(set(x['label'] for x in manifest))==len(manifest)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('running',len(jobs),'of',len(manifest),flush=True)
    def simulate(row):
        pages,label,args=row;t=time.time();stats=subprocess.check_output(args)
        (out/(label+'.json')).write_bytes(stats);v=json.loads(stats)
        assert pages==v['pages']
        print(label,'QPS',round(1024*3e12/v['wall'],1),'any',round(300*v['wire_any_ps']/v['wall'],2),'elapsed',round(time.time()-t,2),flush=True)
    with cf.ThreadPoolExecutor(10) as pool:list(pool.map(simulate,sorted(jobs,reverse=True)))
if __name__=='__main__':main()

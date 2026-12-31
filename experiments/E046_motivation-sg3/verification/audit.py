"""Read-only independent ledger checks for E046. No benchmarks or controller calls."""
from pathlib import Path
from collections import Counter, defaultdict
from functools import lru_cache
import csv, hashlib, json, math, statistics, subprocess, sys, zipfile
import numpy as np

E=Path(__file__).resolve().parents[1]
ROOT=E.parents[1]
R=E/'results'
G=ROOT/'experiments/E039_gpu-ftl-sg3/results'
A=E/'analysis'/(sys.argv[1] if len(sys.argv)>1 else 'main')
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verified(p):
    folder=next(d for d in p.parents if (d/'run.json').exists())
    m=json.loads((folder/'run.json').read_text())
    assert m['status']=='completed' and m['exit_code']==0
    assert sha(p)==m['raw_sha256'][str(p.relative_to(ROOT))], p
    return p
def read(p):return json.loads(verified(p).read_text())
def raw(name):return R/name/'raw'
all_rows=rows(A/'all.csv')
def compare(label,basis,hits,wall_ps,any_ps,wire_ps,useful,pages,lat_ms,rx_ticks):
    x,=[r for r in all_rows if r['basis']==basis and r['method']=='spann' and r['config']==label and r['estimated']=='0']
    values=dict(qps=2048e12/wall_ps,recall=hits/20480,pages_q=pages/2048,any_pct=100*any_ps/wall_ps,
                channel_pct=100*wire_ps/16/wall_ps,useful_GBs=useful*1e3/wall_ps,
                unique_Bq=useful/2048,wire_GBs=pages*4096e3/wall_ps,mean_ms=statistics.mean(lat_ms),
                completion_interval_ms=wall_ps/1e9/len(lat_ms),p99_ms=np.quantile(lat_ms,.99),receiver_pct=100*rx_ticks/3/wall_ps)
    for k,v in values.items():assert math.isclose(v,float(x[k]),rel_tol=1e-10),(k,v,x[k])
    print(label,basis,*(f'{k}={v:.6f}' for k,v in values.items()))

def large():
    with zipfile.ZipFile(ROOT/'experiments/E038_anns-sg3-replay/input/input-001.zip') as z:
        ref=json.loads(z.read('raw/batches.json'))
    assert len(ref)==32
    for mode in ['w1s1','w1s2','w2s2']:
        wall=anyps=wires=rx=0
        lat=[]
        for rep in range(2):
            key=f'{mode}-r{rep}'
            p=raw('wire64-001')/f'r{rep}' if mode=='w2s2' else raw('serial64-001')/key
            old=G/'pipeline-001'/'raw'/key
            item=read(p/'stats.json')
            a=item.pop('wire_any_ps')
            assert item==read(old/'stats.json')
            assert verified(p/'groups.csv').read_bytes()==verified(old/'groups.csv').read_bytes()
            receipt=read(p/'receipt.json')
            hashes={Path(k).name:v for k,v in receipt.get('hashes',receipt.get('sha256')).items()}
            for fn in ['groups.csv','ack.u32','bells.csv']:
                assert hashes[fn]==read(old/'receipt.json')['hashes'][fn]
            assert item['max_link_ps']<=a<=item['link_busy_ps'] and a*3<=item['wall_ticks']
            assert item['pages']==item['delivered']==item['cq_retired']==11559448
            assert item['drained'] and item['peak_qd']==20000 and item['peak_port']<=128
            groups=rows(p/'groups.csv');assert len(groups)==32
            assert max(int(r['end']) for r in groups)==item['wall_ticks']
            for b in range(16):
                parts=[r for r in groups if int(r['batch'])==b]
                refrow,=[r for r in ref if int(r['batch'])==b and int(r['rep'])==rep]
                assert sum(int(r['pages']) for r in parts)==refrow['pages']
                lat.append((max(int(r['end']) for r in parts)-min(int(r['admit']) for r in parts))/3e9)
            wall+=item['wall_ticks'];anyps+=a;wires+=item['link_busy_ps'];rx+=item['rx_ticks']
        compare(mode,'B64',sum(r['hits'] for r in ref),wall/3,anyps,wires,sum(r['useful_B'] for r in ref),sum(r['pages'] for r in ref),lat,rx)

@lru_cache(None)
def stream(name):
    p=raw(name)
    index=read(p/'index.json')
    lookup={}
    for f,tags in index['groups'].items():
        with np.load(f) as z:
            loads=Counter(map(int,z['batch']))
        for i,tag in enumerate(tags):
            assert loads[i]>0 and lookup.setdefault(tag,loads[i])==loads[i]
    spans={}
    for path in sorted(p.glob('order*.txt')):
        ordered=verified(path).read_text().splitlines()
        if not ordered:continue
        file=verified(path.with_name(path.name.replace('order','time')))
        d=np.fromstring(file.read_text(),dtype='i8',sep=' ').reshape(-1,6)
        assert np.all((d[:,0]==d[:,4]) & (d[:,0]*21334==d[:,3]) &
                      (d[:,2]*16>=d[:,3]) & (d[:,2]<=d[:,3]) &
                      (d[:,1]>=d[:,2]*3) & (d[:,5]<=20000))
        offsets=np.cumsum([0]+[lookup[k] for k in ordered])
        assert offsets[-1]==len(d)
        for tag,lo,hi in zip(ordered,offsets,offsets[1:]):
            assert tag not in spans
            spans[tag]=d[lo:hi]
    assert spans.keys()==lookup.keys()
    return index,spans

def small():
    directory=ROOT/'build/tier30/spann'
    full=np.load(directory/'staged/p35.npz')
    truth=np.load(ROOT/'build/laion-ivf/scale/data/30m.gt.npy',mmap_mode='r')[256:1280]
    assert hashlib.sha256(truth.tobytes()).hexdigest().startswith('e5892f7430bd2fae')
    hits=sum(len(set(t).intersection(a)) for a,t in zip(full['answers'].reshape(-1,10),np.tile(truth,(2,1)),strict=True))
    data=full['data'];assert hits==data[:,2].sum()
    lists=np.load(directory/'directory.npz')
    off=lists['record_offsets'];pg=lists['offsets']
    ids=np.memmap(directory/'posting_ids.i32',mode='r',dtype='<i4')
    idx=full['selected_heads'].reshape(512,4,-1)[:,:,:35]
    active=full['active'].reshape(512,4,35).astype(bool)
    tags=[];useful=0
    for b in range(512):
        order=sorted(set(idx[b][active[b]].tolist()))
        useful+=1024*len(np.unique(np.concatenate([ids[off[i]:off[i+1]] for i in order])))
        pages=np.concatenate([np.arange(pg[i],pg[i+1],dtype='<u4') for i in order])
        assert len(pages)==data[b,6]
        tags.append(hashlib.sha256(pages.tobytes()+len(pages).to_bytes(8,'little')+(b%256).to_bytes(8,'little')).hexdigest())
    price=read(raw('price-002')/'prices.json')
    bill={r['n']:statistics.median(r['sq'])+statistics.median(r['cq']) for r in price}
    charges=[]
    for n in data[:,6]:
        i=max(k for k in bill if k<=n);j=min(k for k in bill if k>n)
        charges.append(bill[i]+(bill[j]-bill[i])*(n-i)/(j-i))
    for name,basis in [('clock-001','B4'),('receiver-001','B4-fast-rx')]:
        index,spans=stream(name)
        d=np.concatenate([spans[k] for k in tags])
        assert d.shape==(512,6) and np.array_equal(d[:,0],data[:,6])
        lat=data[:,3]+data[:,4]+d[:,1]/3e9+np.array(charges)/1000
        def check(basis,lat):
            compare('lists=35',basis,hits,math.fsum(lat)*1e9,sum(d[:,2]),sum(d[:,3]),useful,sum(d[:,0]),lat,index['sink']*sum(d[:,0]))
        check(basis,lat)
        if name=='clock-001':
            devices=[]
            for i in range(2):
                with np.load(verified(raw('route-001')/f'timing/spann_p035_r{i}.npz')) as z:
                    devices.append(z['graph_us']+z['expand_us'])
            check('device-plan',lat-data[:,3]+np.concatenate(devices)/1000)

def frontier():
    original=subprocess.check_output(['git','show','855c727:experiments/E028_recall-qps-30m/analysis/primary-points.csv'])
    assert original==(E/'configs/screenshot.csv').read_bytes()
    names={'SPANN':'spann','BANG':'bang','RUMMY-style':'rummy','FusionANNS stopping':'fusion','IVF–RaBitQ Top-256':'ivf'}
    archived={(names[r['method']],','.join(filter(None,(r['variant'],r['setting'])))) for r in rows(E/'configs/screenshot.csv')}
    curve=rows(A/'curve.csv')
    actual={(r['method'],r['config']) for r in curve}
    assert len(actual)==len(curve) and actual<=archived and len(archived)==84
    if A.name=='main':assert actual==archived
    table=rows(A/'targets.csv')
    for r in curve:
        if r['estimated']=='1':assert not r['p99_ms']
        if r['estimated']=='1': assert not any(x['basis']=='B4' and x['config']==r['config'] and x['method']==r['method'] and x['estimated']=='0' for x in all_rows)
    for m in names.values():
        for t in [.9,.92,.94,.95,.96,.97]:
            accepted=[r for r in curve if r['method']==m and r['estimated']=='0' and float(r['recall'])>=t]
            found=[r for r in table if r['method']==m and float(r['target'])==t]
            assert len(found)==bool(accepted)
            if accepted:
                assert float(found[0]['qps'])==max(float(r['qps']) for r in accepted)
    print('coverage',len(actual),'of',len(archived),'estimated',sum(r['estimated']=='1' for r in curve),'selected threshold cells',len(table))
def edges():
    for n in [1,64,4096,20000]:
        p=raw('union-001')/str(n)
        stats=read(p/'stats.json')
        trace=rows(verified(p/'trace.csv'))
        assert len(trace)==n
        begins=[]
        for e in trace:
            a,b=int(e['response']),int(e['done'])-3000
            assert b-a==21334
            begins.append(a)
        gaps=np.diff(sorted(begins))
        occupied=21334+np.minimum(gaps,21334).sum()
        assert stats['wire_any_ps']==occupied and stats['link_busy_ps']==n*21334
        print('response interval cross-check',n,occupied)

def actual_scoring():
    p=raw('actual-001')
    if not (p/'info.json').exists():return {}
    record=read(p/'info.json')
    assert record['vram']<=7*(1<<30)
    gt=np.load(ROOT/'build/laion-ivf/scale/data/30m.gt.npy',mmap_mode='r')[256:1280]
    hits={};scores={}
    for stem,digest in record['source'].items():
        path=raw('spann-supp-001')/'traces'/(stem+'.npz')
        assert sha(verified(path))==digest
        with np.load(path) as z:
            hits[stem]=z['gt_hits']
            assert math.isclose(hits[stem].mean(),float(z['recall']))
            scores[stem]=np.empty(256)
    assert len(hits)==12
    for i in range(256):
        with np.load(verified(p/f'b{i:03}.npz')) as z:
            for stem in hits:
                ids=z[stem+'_answer']
                assert ids.shape==(4,10) and (np.diff(np.sort(ids,axis=1),axis=1)>0).all()
                assert np.array_equal((ids[:,:,None]==gt[4*i:4*i+4,None,:]).any(1),hits[stem][4*i:4*i+4])
                scores[stem][i]=float(z[stem+'_score_us'])
    assert min(float(v.min()) for v in scores.values())>0
    print('supplemental scored queries',sum(len(v)*4 for v in scores.values()),'vram',record['vram'])
    return scores

def full():
    fresh=actual_scoring()
    real_rummy=None
    for candidate in sorted(R.glob('actual-rummy-*')):
        if json.loads((candidate/'run.json').read_text())['status']=='completed' and (candidate/'raw/info.json').exists():
            real_rummy=candidate/'raw'
    if real_rummy:
        facts=read(real_rummy/'info.json')
        assert facts['peak']<7*2**30 and facts['groups']==45865
        gt=np.load(ROOT/'build/laion-ivf/scale/data/30m.gt.npy',mmap_mode='r')[256:1280]
        print('RUMMY scored groups',facts['groups'],'VRAM',facts['peak'])
    costs=read(raw('price-002')/'prices.json')
    fees={a['n']:statistics.median(a['sq'])+statistics.median(a['cq']) for a in costs}
    x=np.array(sorted(fees));ys=np.array([fees[j] for j in x])
    measured=defaultdict(list)
    excess=[]
    for folder in sorted(R.glob('clock-*')):
        if not (folder/'run.json').exists() or json.loads((folder/'run.json').read_text())['status']!='completed':continue
        lookup,spans=stream(folder.name)
        assert lookup['sink']==49054
        for name,tags in lookup['groups'].items():
            path=Path(name)
            with np.load(path) as z:
                mode=str(z['method']);setting=str(z['config'])
                estimated=bool(z['estimated']) if 'estimated' in z else False
                if 'CUPTI' in setting:continue
                elapsed=z['base_us'].copy()
                basis='B4'
                if path.stem in fresh:
                    if setting=='lists=35':basis='B4-split'
                    elapsed=fresh[path.stem]+z['fresh_route_us']
                    estimated=False
                ov=z['overlap_us'];batch=z['batch']
                d=np.concatenate([spans[h] for h in tags])
                n,ticks,active,wire,_,_=d.T
                assert np.array_equal(np.diff(z['cuts']),n)
                charge=np.interp(n,x,ys)+ticks/3e6
                if mode=='rummy' and estimated:
                    assert np.all(charge[ov>0]<ov[ov>0])
                    excess.append(float((ov-charge)[ov>0].min()))
                    assert math.isclose(elapsed.sum()+ov.sum()+z['archive_first_us'].sum(),float(z['archive_mean_batch_ms'])*256000,rel_tol=1e-10)
                if real_rummy and mode=='rummy' and estimated:
                    depth=int(setting.split('=')[1])
                    with np.load(verified(real_rummy/f'p{depth}.npz')) as new:
                        assert str(new['trace_sha'])==sha(verified(path))
                        answer=new['answers'];duration=new['compute_us']
                        assert answer.shape==(1024,10) and (duration>0).all()
                        assert (np.diff(np.sort(answer,axis=1),axis=1)>0).all()
                        hits=(answer[:,:,None]==gt[:,None,:]).any(1)
                        assert math.isclose(hits.mean(),float(z['recall'])) and duration.shape==charge.shape
                        if depth==320:basis='B4-split'
                        elapsed=new['pre_us']+new['post_us']
                        for row in range(256):
                            sel=batch==row
                            gpu=duration[sel];reads=charge[sel]
                            elapsed[row]+=reads[0]+gpu[-1]+sum(max(a,b) for a,b in zip(gpu[:-1],reads[1:],strict=True))
                        estimated=False
                else:np.add.at(elapsed,batch,np.maximum(ov,charge))
                measured[mode,setting,basis,int(estimated)].append((float(z['recall']),elapsed,active.sum(),wire.sum(),n.sum()))
    matched=set()
    for r in rows(A/'curve.csv')+[r for r in all_rows if r['basis']=='B4-split']:
        k=r['method'],r['config'],r['basis'],int(r['estimated'])
        assert k not in matched
        matched.add(k)
        vals=measured[k]
        assert len(vals)==int(r['passes'])
        rec,arrays,active,wire,pages=zip(*vals)
        total=np.concatenate(arrays)
        micros=math.fsum(total)
        for name,value in dict(qps=1024e6*len(vals)/micros,recall=statistics.mean(rec),any_pct=sum(active)/micros/1e4,channel_pct=sum(wire)/micros/16e4,wire_GBs=sum(pages)*4.096/micros,mean_ms=micros/len(total)/1000,p99_ms=np.quantile(total,.99)/1000).items():
            assert math.isclose(float(r[name]),value,rel_tol=1e-10),(k,name,r[name],value)
    assert matched==measured.keys(),(matched-measured.keys(),measured.keys()-matched)
    print('priced keys',len(measured),'replayed per-pass curves',sum(map(len,measured.values())),'RUMMY conditional slack (us)',min(excess) if excess else None)

if __name__=='__main__':
    assert __debug__
    edges();large();small();frontier()
    if A.name=='main':full()

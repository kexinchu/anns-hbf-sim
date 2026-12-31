"""T202 independent raw answers and service-clock reducer. Run once from project root."""
import csv, hashlib, json, math
from collections import defaultdict
from pathlib import Path
import numpy as np

e = Path('experiments/E055_recall-h200')
r = e / 'results'
s = Path('experiments/E050_serial-sharing/results')
gt = np.load('build/laion-ivf/scale/data/30m.gt.npy')[256:1280, :10]
q = np.load('build/laion-ivf/graph-v1/query.npy')[:1024]
def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()
assert digest(gt) == 'e5892f7430bd2faeb52c1b38b36b6899739d012e6964efd9117001b354c0ca16'
assert digest(q) == 'cbd05e552a87abbca24c724a1acb84d5595d83b5c4afca688c648d967779f05b'

def load(f):
    return json.loads(f.read_text())
def read(f, key='answers'):
    with np.load(f) as z:
        return z[key][:1024]

def answers(z, name):
    method = str(z['method'])
    if method == 'spann':
        p = int(name.split('_p')[1])
        if not str(z['answer_sha']):
            return read(r/'lists-003/raw/verified_answers.npz',f'spann_p{p:03d}_r0_answers')
        ans = read(f'build/tier30/spann/staged/p{p}.npz')
    elif method == 'rummy':
        p = int(name.split('_p')[1])
        if p in {80,160,320,480}:
            ans = read(f'build/tier-frontier/rummy/30m.p{p}.n1024.npz')
        else:
            ans = read(f'experiments/E046_motivation-sg3/results/actual-rummy-002/raw/p{p}.npz')
    elif method == 'cagra':
        cap=int(z['iteration_cap'])
        waveform=Path(str(z['source_trace']))
        assert load(waveform.parents[1]/'run.json')['status']=='completed'
        src=np.memmap(r/'cagra-002/raw/answers.bin',dtype='<u4',shape=(129,1024,10,2),mode='r')
        ans=np.array(src[cap,:,:,0])
        assert np.array_equal(ans,read(waveform))
        p1,p2=[load(r/n/'raw/price.json') for n in ('gpu-001','gpu-002')]
        prices={k:np.median(p1[k]+p2[k]) for k in p1}
        last=np.median(load(r/'gpu-002/raw/finish.json')['finish'])
        with np.load(waveform) as w:
            qshape=w['by_query']
            assert qshape.shape==(256,2*cap+1,4)
            assert np.array_equal(w['batch'],z['batch']) and np.array_equal(w['cuts'],z['cuts'])
            sz=qshape[:,::2].max(2)
            hist=np.bincount(((sz.ravel()+7)//8).astype('i4'),minlength=17)
            assert len(hist)==17 and np.all(sz[:,0]==128)
            compute=sum(prices[f'score{i*8}']*hist[i] for i in range(1,17))
            total=compute+256*(prices['clear0']+(cap+1)*prices['vec128']+cap*prices['adj2']+last)
            assert math.isclose(total,z['pre_us'].sum()+z['post_us'].sum())
            assert z['app_min_us']<=total<=z['app_max_us']
        return ans
    else:
        return z['answers']
    assert digest(ans)==str(z['answer_sha'])
    return ans
fees=load(Path('experiments/E046_motivation-sg3/results/price-002/raw/prices.json'))
knots=[f['n'] for f in fees]
assert min(knots)==1 and max(knots)==524288

def tariff(f,key):
    blocks=math.ceil(f['n']/256)
    speed=(67/14.56128)*(min(blocks,132)/132)/(min(blocks,24)/24)
    local=np.median(f[key])
    return min(local,max(1,local/max(1,min(67/14.56128,speed))))
table={k:[tariff(f,k) for f in fees] for k in ['sq','cq']}
anchors = dict(bang='bang_pq128_l077',ivf='ivf_p350',fusion='fusion_p350',rummy='rummy_p300',spann='spann_p35')
prior = {row['method']:row for row in csv.DictReader((s.parent/'analysis/grid.csv').open()) if row['B']=='4' and row['level']=='L1'}
rows=defaultdict(list)
result={}
for run in sorted(r.glob('clock-*')):
    h=load(run/'run.json')
    if h['status'] != 'completed':
        continue
    for m in sorted((run/'raw').glob('*.meta.json')):
        name=m.name.split('.')[0]
        assert name not in result
        rawfile=m.with_name(name+'.json')
        for f in (m,rawfile):
            assert h['raw_sha256'][str(f)]==hashlib.sha256(f.read_bytes()).hexdigest()
        a=load(m)
        v=load(rawfile)
        src=Path(a['input'])
        meta=load(src.parents[1]/'run.json')
        assert meta['status']=='completed' and meta['raw_sha256'][str(src)]==a['input_sha']
        method=a['method']
        with np.load(src) as z:
            ans=answers(z,name)
            assert ans.shape==(1024,10) and ans.min()>=0 and ans.max()<30000000
            assert np.diff(np.sort(ans.astype('i8'),axis=1),axis=1).min()>0
            hits=(ans[:,:,None]==gt[:,None,:]).any(axis=1).sum(axis=1)
            key='hits_q' if 'hits_q' in z else 'hits'
            if key in z: assert np.array_equal(hits,z[key])
            recall=int(hits.sum())/10240
            assert int(hits.sum())==a['hits10'] and recall==a['recall']==float(z['recall'])
            lens=np.diff(z['cuts'])
            assert lens.min()>0 and len(lens)==a['rounds']
            assert lens.max()<=524288
            for k in ('sq','cq'):
                assert math.isclose(np.interp(lens,knots,table[k]).sum(),a[k+'_us'])
            assert int(z['private_bytes']+z['shared_bytes']+32*lens.max())==a['bytes']<=7*2**30
            assert int(lens.sum())==a['pages']==v['pages']==v['sense']+v['hits']
            assert math.isclose(float(z['pre_us'].sum()+z['post_us'].sum()),a['app_us'])
            assert (z['pre_us']>=0).all() and (z['post_us']>=0).all()
        t=np.array(v['batches'])
        assert t.shape==(256,2) and t[0,0]==0 and t[-1,1]==v['wall']
        assert np.array_equal(t[:-1,1],t[1:,0])
        spans=t[:,1]-t[:,0]
        assert min(spans)>0 and v['peak_qd']<=20000 and v['rx']==4096*a['pages']
        assert 0<=v['wall']-v['gpu']-v['live_time']<=2*len(lens)
        assert abs(v['gpu']-(a['app_us']+a['sq_us']+a['cq_us'])*3e6)<=len(lens)+.01
        qps=4*t.shape[0]*3e12/spans.sum()
        assert math.isclose(qps,a['qps']) and math.isclose(4000/qps,a['mean_ms'])
        assert math.isclose(np.percentile(spans,99)/3e9,a['p99_ms'])
        if anchors.get(method)==name:
            x=prior[method]
            old=s/x['run']/'raw'/(method+'_b4_L1.json')
            assert rawfile.read_bytes()==old.read_bytes(),name
            assert float(x['recall'])==recall and math.isclose(qps,float(x['qps']))
            print('byte-identical E050 anchor',name,qps)
        rows[method].append((recall,qps,name))
        result[name]=(recall,qps)
for method,pts in sorted(rows.items()):
    print(method,len(pts),len({p[0] for p in pts}),min(pts)[0],max(pts)[0],max((q,k,i) for k,q,i in pts if k>=0.95))
print(len(result),'points')
def readcsv(name):
    with (e/'analysis'/name).open() as fp:return list(csv.DictReader(fp))
points=readcsv('points.csv')
assert len(result)==len(points)==116 and set(result)=={p['point'] for p in points}
pri={2,4,6,8,10,12,16,20,24,32,48,64,96,128}
for p in points:
    name=p['point']
    k,v=result[name]
    assert float(p['recall_at_10_pct'])==k*100 and int(p['hits'])==k*10240
    assert math.isclose(v,float(p['qps']))
    primary=not (name.startswith('bang_pq224') or (name.startswith('cagra') and int(name[-3:]) not in pri))
    assert (p['grid']=='primary')==primary
    for key,delta in (('plus',.2),('minus',-.2)):
        assert math.isclose(1.024e9/(float(p['wall_us'])+delta*float(p['application_us'])),float(p[f'qps_app_{key}_20pct']))
for method in rows:
    rates={result[p['point']][0] for p in points if p['grid']=='primary' and p['point'].startswith(method+'_')}
    assert len(rates)>=3 and max(rates)>=.95
for group in ('primary','all'):
    expected={}
    for threshold in (80,85,90,92,95,96,97,98):
        for method,pts in rows.items():
            elig=[(v,n) for k,v,n in pts if k*100>=threshold and
                  (group=='all' or any(p['point']==n and p['grid']=='primary' for p in points))]
            if elig:expected[(threshold,method)]=max(elig)[1]
    found=readcsv('thresholds_'+group+'.csv')
    assert len(found)==len(expected)==43
    assert {(int(x['min_recall_pct']),x['point'].split('_')[0]):x['point'] for x in found}==expected
    for x in found:
        assert next(p for p in points if p['point']==x['point'])=={k:v for k,v in x.items() if k!='min_recall_pct'}
assert [x for x in found if x['min_recall_pct']=='95']==readcsv('at95.csv')
print('PASS: both grids, all threshold choices, six-method criterion, sensitivity columns')

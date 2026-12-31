"""T181. Retrieve checked E047 list traces and emit strict W1 E050 shapes."""
import csv,json,hashlib,sys
from pathlib import Path
import numpy as np
X=Path(__file__).resolve().parents[1]
E=X.parent/'E047_h200-comparison'
A=X.parent/'E049_original-serial'
sys.path.insert(0,str(E/'code'))
import list_layout as L
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
lookup={(r['method'],int(r['B'])):r for r in csv.DictReader((A/'analysis/grid.csv').open()) if r['method'] in ('spann','rummy')}
def parent(m,b):
    row=lookup[m,b]
    src=E/'results'/row['parent_run']
    h=src/'raw'/f'{m}_b{b}.json'
    assert json.loads((src/'run.json').read_text())['raw_sha256'][str(h.relative_to(X.parents[1]))]==sha(h)
    hdr=json.loads(h.read_text())
    assert sha(hdr['source'])==hdr['source_sha']
    with np.load(hdr['source']) as f:z=dict(f)
    assert z['recall']==float(row['recall']) and z['useful_bytes'].sum()==hdr['useful']
    z.update(parent_file=hdr['source'],parent_sha=hdr['source_sha'])
    return z
def serialize(z,level,plan=None):
    # E047 applied one bandwidth floor per stage of each round before
    # moving the previous round's scan to the preceding post price.
    f=lambda k:np.maximum(z[k+'_us'],z[k+'_host_us']+z[k+'_bytes']/4.8e6)
    first=np.r_[True,np.diff(z['batch'])!=0];last=np.r_[np.diff(z['batch'])!=0,True]
    pre=f('pre');post=f('post');over=f('overlap')
    assert (over[first]==0).all()
    post[~last]+=over[~first]
    out={k:z[k] for k in ['method','B','recall','shared_bytes','private_bytes','spans','cuts','batch',
               'list_cuts','useful_bytes','scored_n','batch_size','hits_q','answer_sha','parent_file','parent_sha']}
    if z['method']=='rummy':out['private_bytes']-=8192*4096
    planner=np.zeros_like(pre)
    if plan is not None:planner[first]=plan
    assert np.all(planner<=pre+1e-6) and (planner>=0).all()
    out.update(level=level,pre_us=pre,post_us=post,planner_us=planner)
    return out
def save(root,trace):
    m=str(trace['method']);b=int(trace['B']);lv=str(trace['level'])
    path=root/'traces'/f'{m}_b{b}_{lv}.npz';path.parent.mkdir(exist_ok=True)
    assert len(trace['batch'])==len(trace['cuts'])-1==len(trace['pre_us'])==len(trace['post_us'])
    assert np.array_equal(np.add.reduceat(trace['spans'][:,1],trace['list_cuts'][:-1]),np.diff(trace['cuts']))
    assert np.all(np.diff(trace['cuts'])>0)
    assert trace['scored_n'].sum()==(40434371 if m=='spann' else 308637084)
    assert int(trace['hits_q'].sum())==(9735 if m=='spann' else 9745)
    size=int(trace['shared_bytes'])+int(trace['private_bytes'])+32*np.diff(trace['cuts']).max()
    assert np.all(trace['pre_us']>=0) and np.all(trace['post_us']>=0)
    if size<=7<<30:assert trace['pre_us'].sum()>0 and trace['post_us'].sum()>0
    print(m,b,lv,len(trace['batch']),trace['cuts'][-1],size,'GiB',round(size/2**30,6),'ms',round((trace['pre_us'].sum()+trace['post_us'].sum())/1000,4),flush=True)
    with path.open('xb') as f:np.savez(f,**trace)
def rprivate(b,n):
    # Original code retains a dense [query, list, 10] area. Remove its second 32 MiB slot.
    return 8192*4096+b*32768*4+n*(16+((b+31)//32)*4)+n*b*80+b*(512*4+80)
def layout_rummy(b,z):
    h,active,ans,starts,npages,lengths,_=L.get('rummy')
    assert L.signature(ans)==str(z['answer_sha']) and np.all(active)
    ids=np.sort(h.reshape(-1,b*300),axis=1,kind='stable')
    assert (np.diff(np.sort(h,axis=1),axis=1)>0).all()
    spans=np.column_stack((starts[ids.ravel()],npages[ids.ravel()])).astype('u4')
    groups=[];batch=[]
    for j,v in enumerate(ids):
        k=L.group_cuts(npages[v]);groups.extend(np.diff(k));batch.extend([j]*(len(k)-1))
    list_cuts=np.r_[0,np.cumsum(groups,dtype='i8')]
    cuts=np.r_[0,np.cumsum(np.add.reduceat(spans[:,1],list_cuts[:-1]),dtype='i8')]
    scores=np.add.reduceat(lengths[ids.ravel()],list_cuts[:-1]).astype('i8')
    assert max(np.diff(cuts))<=8192 and cuts[-1]==77275104
    return dict(method='rummy',B=b,spans=spans,list_cuts=list_cuts,cuts=cuts,batch=np.asarray(batch,'i4'),
        scored_n=scores,unique_lists=np.full(len(ids),b*300,'i4'),
        **{k:z[k] for k in ('hits_q','batch_size','useful_bytes','answer_sha','recall','parent_file','parent_sha')})
if __name__=='__main__':
    root=Path(sys.argv[1])
    for m,b in sorted(lookup):
        if m!='rummy':continue
        z=parent(m,b)
        assert int(z['private_bytes'])==rprivate(b,int(max(z['unique_lists'])))+8192*4096
        # Legacy E047 recorded planning and route together. No isolated planning timer.
        u=serialize(z,'L1');u['route_plan_host_us']=np.asarray(z['pre_host_us'])
        save(root,u)
        w=layout_rummy(b,z)
        if b==1:
            for k in ('spans','batch','cuts','list_cuts','scored_n'):np.testing.assert_array_equal(w[k],z[k])
            save(root,dict(u,level='L0'))
        elif b==1024:
            w.update(shared_bytes=z['shared_bytes'],private_bytes=rprivate(b,300*b),level='L0',invalid=1)
            for k in ('pre_us','post_us','planner_us'):w[k]=np.zeros(len(w['batch']))
            assert w['private_bytes']>7<<30
            save(root,w)

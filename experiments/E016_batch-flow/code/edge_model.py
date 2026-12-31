"""Three policies and counterfactuals on a single matching GPU cost trace."""
from pathlib import Path
import csv, ctypes as ct, json, subprocess, sys, tempfile
import numpy as np
e=Path(__file__).resolve().parents[1]
cfg=json.loads((e/'configs/border.json').read_text())
src=e/'results'/sys.argv[2]/'raw'
out=Path(sys.argv[1])
smoke='smoke' in sys.argv[2]
raw=np.load(src/'trace.npz')
pages=np.memmap(src/'pages.i32',dtype='<i4',mode='r')
d=raw['data']
assert (d[:,20]==np.cumsum(np.r_[0,d[:-1,13]])).all() and int(d[:,13].sum())==pages.size
assert (d[:,18]<=7*2**30).all()
assert raw['columns'][22]=='nominal'
base=d[:,18].max()-raw['fixed_buffers'].sum()
assert base>0 and cfg['receive_gbs']==3000 and cfg['qd']==20000 and cfg['link_gbs']==3072
assert cfg['channels']==16 and cfg['banks']==20000 and cfg['sense_us']==20
q0=np.load('build/tier30/spann/staged/p35.npz')
truth=np.load('build/laion-ivf/scale/data/30m.gt.npy')[256:1280]
qid=np.concatenate([np.arange(int(r[1]),int(r[1]+r[2]))+int(r[0])*1024 for r in d])
assert np.array_equal(raw['answer'],q0['answers'][qid])
hit=(raw['answer'][:,:,None]==truth[qid%1024,None,:]).any(2).sum(1)
def membership(r,m):return np.sort(np.where(m,r.astype('i8'),-1),axis=1)
drift=np.any(membership(q0['selected_heads'][qid],q0['active'][qid])!=membership(raw['live_heads'],raw['live_active']),axis=1)
offsets=np.cumsum(np.r_[0,d[:-1,2]]).astype('i8')
assert np.array_equal(np.add.reduceat(hit,offsets),d[:,16])
assert np.array_equal(np.add.reduceat(drift.astype('i8'),offsets),d[:,17])
print(len(d),'observations',len(qid),'query cost traces, differences',drift.sum(),'peak',d[:,18].max(),'resident',base,flush=True)
tmp=tempfile.TemporaryDirectory()
so=Path(tmp.name)/'media.so'
subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared',str(e/'code/media.cpp'),'-o',str(so)],check=True)
replay=ct.CDLL(str(so)).replay
replay.restype=ct.c_double
replay.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p]
clock_cache={}
def media(r,gap):
    n,first,off=map(int,r[[13,12,20]])
    key=(off,round(gap*3e9))
    if key not in clock_cache:
        ready=np.zeros(n,'f8')
        ready[first:]=gap
        v=replay(n,pages[off:off+n].ctypes.data,ready.ctypes.data)
        assert np.isfinite(v) and v>0
        clock_cache[key]=v
    return clock_cache[key]

# One non-preemptive GPU queue. One HBF batch at a time, both
# releases within a batch share all credits, channels and the receiver.
cols='admit start first last media_start media_done score_start done idle'.split()
def run(a,w,kind):
    n=len(a)
    t=np.full((n,len(cols)),np.nan)
    t[:min(w,n),0]=0
    now=0.; last_media=0.
    send=done=0
    while done<n:
        if done<send and (t[done,5]<=now or send>=min(n,done+w)):
            r=a[done]
            t[done,8]=max(0.,t[done,5]-now)
            now=max(now,t[done,5])
            t[done,6]=now
            now+=r[10]+r[11]*(.5 if kind=='half_score' else 1)
            t[done,7]=now
            if done+w<n: t[done+w,0]=now
            done+=1
        else:
            r=a[send]
            assert send<min(n,done+w)
            pre1=sum(r[4:7])+cfg['control_us']*.001*(w>1)
            pre2=sum(r[7:10])
            t[send,1:4]=[now,now+pre1,now+pre1+pre2]
            now=t[send,3]
            at=t[send,2] if kind=='early' else (t[send,0] if kind=='oracle' else now)
            start=max(last_media,at)
            gap=max(0.,now-start) if kind=='early' else 0.
            last_media=start+media(r,gap)
            t[send,4:6]=[start,last_media]
            send+=1
    assert np.isfinite(t).all()
    assert np.all(t[:,6]>=t[:,5]) and np.all(t[:,1]>=t[:,0])
    return t

def write(name,rows):
    with (out/name).open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
result=[];stages=[];lines={}
for b in cfg['batch']:
    for split in range(1+(b>1)):
        data=d[(d[:,22]==b)&(d[:,3]==split)]
        a=data[np.lexsort((data[:,1],data[:,0]))]
        assert np.array_equal(a[:,1],np.tile([0] if smoke else np.arange(0,1024,b),2))
        assert np.all(np.sort(a[:,0])==a[:,0])
        assert np.array_equal(a[:,2],np.minimum(b,1024-a[:,1]))
        nq=int(sum(a[:,2]))
        assert nq==2048
        recall=a[:,16].sum()/(10*nq)
        if not smoke: assert a[:,16].sum()==19470
        route=(a[:,4]+a[:,7]).mean()
        mapping=(a[:,5]+a[:,8]).mean()
        sq=(a[:,6]+a[:,9]).mean()
        first=a[:,4:7].sum(1).mean()
        stages.append(dict(b=b,split=split,queries=nq,recall=recall,live_set_diff=int(a[:,17].sum()),live_diff_rate=a[:,17].sum()/nq,
                      pages_q=a[:,13].sum()/nq,unique_q=a[:,21].sum()/nq,peak_pages=int(a[:,13].max()),route_ms=route,
                      map_ms=mapping,sq_ms=sq,cq_ms=a[:,10].mean(),score_ms=a[:,11].mean(),first_ms=first,
                      last_ms=route+mapping+sq,first_share=a[:,12].sum()/a[:,13].sum()))
        for kind in (['early','delay'] if split else ['bulk','oracle','half_score']):
            for w in cfg['window']:
                t=np.stack([run(group,w,kind) for group in np.split(a,2)])
                lines[f'{kind}_b{b}_w{w}']=t
                rep_ms=t[:,-1,7]
                elapsed=rep_ms.sum()
                # Every query in a partial final batch pays that batch's actual duration.
                lat=np.repeat((t[:,:,7]-t[:,:,0]).ravel(),a[:,2].astype(int)).reshape(2,1024)
                peak=a[:,13].max()
                vram=(base+w*peak*4096+(w-1)*(30000000+28*peak+(4<<20)))/2**30
                gpu=(t[:,:,3]-t[:,:,1]+t[:,:,7]-t[:,:,6]).sum()
                idle=t[:,:,8].sum()
                assert abs(elapsed-gpu-idle)<1e-6
                method={'bulk':'serial' if w==1 else 'prefetch','early':'early'}.get(kind,kind)
                reason='+'.join(t for t,flag in [('memory',vram>7),('mean',lat.mean()>10)] if flag) or 'ok'
                result.append(dict(kind=kind,method=method,b=b,w=w,status=reason,vram_gib=vram,qps=nq*1000/elapsed,
                    mean_ms=lat.mean(),p99_ms=np.percentile(lat,99),recall=recall,
                    useful_gbs=a[:,21].sum()*1024/elapsed/1e6,wire_gbs=a[:,13].sum()*4096/elapsed/1e6,
                    gpu_ms=gpu/len(a),exposed_ms=idle/len(a),gpu_ceiling_qps=nq*1000/gpu,idle_pct=100*idle/elapsed,
                    media_busy_after_last_ms=(t[:,:,5]-t[:,:,3]).clip(min=0).mean(),
                    media_queue_ms=(t[:,:,4]-(t[:,:,2] if kind=='early' else t[:,:,0] if kind=='oracle' else t[:,:,3])).mean(),
                    qps0=nq*500/rep_ms[0],qps1=nq*500/rep_ms[1],mean0=lat[0].mean(),mean1=lat[1].mean(),
                    run0_ms=rep_ms[0],run1_ms=rep_ms[1]))
        print('done',b,split,'clocks',len(clock_cache),flush=True)
write('stages.csv',stages)
write('policies.csv',result)
np.savez_compressed(out/'timelines.npz',columns=cols,**lines)
for m in ['serial','prefetch','early','delay','oracle','half_score']:
    valid=[x for x in result if x['method']==m and x['status']=='ok']
    if valid: print('Best',m,max(valid,key=lambda r:r['qps']))
tmp.cleanup()

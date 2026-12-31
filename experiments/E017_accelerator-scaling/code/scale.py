"""Project uninstrumented E016 stages, preserving launch/sync/host residuals."""
import numpy as np
from calibrate import CFG,R,stages
BW=CFG['hbm_gbs']
RX=CFG['hbf_receive_gbs']
# Output names are in ms. Host includes D2H/H2D, synchronization and
# unexplained non-kernel time, not a measurement of CPU utilization.
fields=['first','second','post','core_free','core_busy','residual','device_other','indirect_old','hot_old','clipped','read_mb','route','map_sq','cq','merge','route_residual']
def project(data,fit,mode):
    res=np.zeros((len(data),len(fields)))
    shapes=set((b,s) for b,s,_ in fit)
    for ii,r in enumerate(data):
        b,split=map(int,r[2:4])
        ref=min((n for n,s in shapes if s==split),key=lambda n:(abs(n-b),n))
        wall=r[4:12]
        projected=np.zeros(8)
        residual=np.zeros(8)
        clipped=0
        cold=hot=0.
        for j,stage in enumerate(stages):
            if not wall[j]:continue
            m=fit[ref,split,stage]
            device=m['other_device_ms']
            scaled=m['scaled_other_ms']
            if stage=='score':
                cold=r[15]*m['ns_per_record']/1e6
                hot=r[15]*fit[ref,split,'hot']['ns_per_record']/1e6
            v=wall[j]
            part=device+(cold if stage=='score' else 0.)
            factor=min(1.,v/max(part,1e-12))
            if factor<1:clipped+=1
            if stage=='score':
                cold*=factor
                hot=min(cold,hot*factor)
            residual[j]=max(0.,v-part)
            if mode=='host_half':residual[j]*=.5
            projected[j]=residual[j]+(device if mode=='legacy' else scaled)*factor
        # 512 half values, slot and ID indirections and partial top-k bytes.
        # All logical records are charged, including duplicate list entries.
        mb=r[15]*1040/1e6
        full=max(cold*CFG['source_gbs']/BW,mb/BW)
        core=max(hot/R,full)
        if mode=='serial_mix': core=max(mb/BW,hot/R+(cold-hot)*CFG['source_gbs']/BW)
        elif mode=='compute_only': core=max(mb/BW,cold/R)
        elif mode=='mem_only': core=full
        elif mode=='slow_hbm': core=max(hot/R,mb/4200,cold*CFG['source_gbs']/4200)
        elif mode=='legacy':core=cold
        busy=max(core,mb/((4200 if mode=='slow_hbm' else BW)-RX))
        if mode in ('legacy','independent','no_media'):busy=core
        first,second=sum(projected[:3]),sum(projected[3:6])
        post=sum(projected[6:])
        res[ii]=[first,second,post,core,busy,residual.sum(),projected.sum()-residual.sum(),cold,hot,
                 clipped,mb,projected[0]+projected[3],first+second-projected[0]-projected[3],
                 projected[6],projected[7],residual[0]+residual[3]]
    if mode=='legacy':np.testing.assert_allclose(res[:,:4].sum(1),data[:,4:12].sum(1),atol=1e-10)
    return res

def shared_end(begin,free,busy,windows):
    """Piecewise remaining work. HBF writes have priority during return windows."""
    if free>=busy or not windows or begin>=windows[-1][1]:return begin+free
    t=begin
    left=1.
    for u,v in windows:
        if v<=t:continue
        if u>t:
            if u>=t+left*free:return t+left*free
            left-=(u-t)/free
            t=u
        if v>=t+left*busy:return t+left*busy
        left-=(v-t)/busy
        t=v
    return t+left*free

clock_fields='admit start first last media_start media_done score_start done idle contention_ms core_ms media_active'.split()
def schedule(ids,projected,media,w,split,mode):
    """GPU FIFO with ready results first. HBF FIFO by batch as in E016."""
    n=len(ids)
    times=np.zeros((n,len(clock_fields)))
    windows=[]
    now=media_tail=0.
    send=done=0
    def issue(k):
        nonlocal media_tail
        ix=ids[k]
        t=times[k]
        if mode=='no_media':
            t[4]=t[5]=t[3]
            return
        start=max(media_tail,t[0] if mode=='oracle' else (t[2] if split and mode!='delay' else t[3]))
        gap=max(0.,t[3]-start) if split and mode not in ('oracle','delay') else 0.
        media_tail=start+media.time(ix,gap)
        t[4:6]=start,media_tail
        offset=.020+64/3e6
        if split and gap>=media.A[ix]:
            windows.extend(((start+offset,start+media.A[ix]),(start+gap+offset,media_tail)))
            t[11]=media.A[ix]+media.B[ix]
        else:
            windows.append((start+offset,media_tail))
            t[11]=media_tail-start
    if mode=='oracle':
        for k in range(min(w,n)):issue(k)
    while done<n:
        if done<send and (times[done,5]<=now or send==min(n,done+w)):
            t=times[done]
            first,second,post,free,busy=projected[ids[done],:5]
            t[8]=max(0.,t[5]-now)
            t[6]=max(now,t[5])
            # CQ precedes the distance kernel, the merge/return follows it.
            start=t[6]+projected[ids[done],13]
            while windows and windows[0][1]<=start:windows.pop(0)
            end=shared_end(start,free,busy,windows)
            t[9]=max(0.,end-start-free)
            t[10]=end-start
            now=end+projected[ids[done],14]
            t[7]=now
            if done+w<n:
                times[done+w,0]=now
                if mode=='oracle':issue(done+w)
            done+=1
        else:
            assert send<min(n,done+w)
            first,second=projected[ids[send],:2]
            t=times[send];t[1]=now
            now+=first+CFG['window_us']*.001*(w>1)
            t[2]=now
            now+=second
            t[3]=now
            if mode!='oracle':issue(send)
            send+=1
    assert (times[:,6]+1e-10>=times[:,5]).all() and (times[:,1]+1e-10>=times[:,0]).all()
    return times

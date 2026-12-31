"""Necessary constraints for every real-valued fixed fraction, after calibration.

The primary gate already fails at the optimistic resource bound. A second
bound also includes the interval up to the first score and the last tail of
each pass. This does not assume the simulated issue order of later pages.
"""
from charge import *

def bounds():
    bill,best,pr,service=charges(E/"results/primary-001/raw")
    raw=np.load(E/"results/primary-001/raw/timeline.npz")
    batch,_,_=inputs()
    # Separate fixed and SM-scaled terms for front and tail, per batch.
    values=[]
    for b in batch:
        i=b["i"];f,t=service[i];z=bill[i]
        values.append((pr[i,0]+.01-f, f+z["owner_ms"]+z["reset_ms"],
                       pr[i,2]-t+z["fence_ms"],t+z["merge_ms"],z["hot_ms"]))
    components=np.array(values)
    assert components.min()>0
    a,b,c,d,s=components.mean(0)
    h=a+c;g=b+d
    goal=sum(r["distinct"] for r in batch)*1024/32/1e9
    lo=s/goal;hi=1-g/(goal-h)
    # The falling score roof and rising control roof meet at a unique point.
    left=0.;right=1.
    for _ in range(80):
        r=.5*(left+right)
        if s/r>h+g/(1-r):left=r
        else:right=r
    root=.5*(left+right)
    time=max(h+g/(1-root),s/root)
    assert lo>hi and time>goal
    print("Goal ms per batch",goal,"H G S",h,g,s)
    print("Need rho >",lo,"and rho <",hi,"for either side to keep up")
    print("Resource-only minimizer",root,"time",time,"optimistic useful GB/s",1000*goal/time)
    score_relief=100*(1.-goal*hi/s)
    print("Aggregate score cost cut needed at fixed control, percent",score_relief)
    def launch_bound(rho):
        whole=0.
        # Two independent startup/drain intervals. For either pass the score
        # pipeline may not start during the first control action, and it must
        # stop before at least one final merge. Choosing the cheapest of the
        # 16 possible tails remains a valid lower bound.
        for part in np.split(components,2):
            initial,device,last,finish,score=part.T
            start=initial+device/(1-rho)
            tail=last+finish/(1-rho)
            first_return=.020+1024/192e6+1024/3000e6
            whole+=max((start+tail).sum(),start[0]+first_return+score.sum()/rho+tail.min())
        return whole/32
    # Every tail increases with rho. On each interval use the left endpoint
    # for all increasing terms and the right endpoint for all scoring terms.
    # These interval lower bounds need no convexity assumption.
    edge=np.arange(100001,dtype=float)/1e5
    fast=1/(1-edge[:-1])
    work=1/edge[1:]
    total=np.zeros_like(work)
    for part in np.split(components,2):
        initial,device,last,finish,score=part.T
        control=(initial+last).sum()+(device+finish).sum()*fast
        tail=np.minimum.reduce([x+y*fast for x,y in zip(last,finish)])
        score_bound=initial[0]+device[0]*fast+.020+1024/192e6+1024/3000e6+score.sum()*work+tail
        total+=np.maximum(control,score_bound)
    stronger=total.min()/32
    print("Two-pass launch/drain bound ms",stronger,"optimistic useful GB/s",1000*goal/stronger)
    assert stronger>time
    for r in rows(E/"results/primary-001/raw/grid.csv"):
        if r["path"]!="direct":continue
        rho=float(r["sm_fraction"])
        m=raw[r["key"]+"_inputs"]
        np.testing.assert_allclose(m[:,4:7].mean(0),[a+b/(1-rho),c+d/(1-rho),s/rho])
        assert float(r["batch_us"])*.001>=launch_bound(rho)-1.e-8
if __name__=="__main__":bounds()

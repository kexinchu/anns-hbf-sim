"""Analytic homogeneous 8-node chain and adaptive Simpson integration, in ms and kelvin."""
import bisect
import math

N = 8
KB_EV_K = 8.617333262145e-5
C_J_K = 1e-6
G_W_K = 0.01
MODES = [(2*k+1)*math.pi/(2*N+1) for k in range(N)]
LAM = [2*(1-math.cos(theta))*G_W_K/C_J_K/1000 for theta in MODES]
U = [[2*math.sin((j+1)*theta)/math.sqrt(2*N+1) for theta in MODES] for j in range(N)]


def rate(celsius):
    return math.exp(1.040/KB_EV_K*(1/358.15 - 1/(273.15+celsius)))


def integral(f, a, b, tol=2e-11):
    if a == b:
        return 0.
    def piece(x,y,fx,fm,fy):
        return (y-x)*(fx+4*fm+fy)/6
    def recurse(x,y,fx,fm,fy,old,t,depth):
        mid=(x+y)*.5
        fl=f((x+mid)*.5)
        fr=f((mid+y)*.5)
        l=piece(x,mid,fx,fl,fm); r=piece(mid,y,fm,fr,fy)
        correction=(l+r-old)/15
        if abs(correction)<=t or depth==0:
            return l+r+correction
        return recurse(x,mid,fx,fl,fm,l,t/2,depth-1)+recurse(mid,y,fm,fr,fy,r,t/2,depth-1)
    mid=(a+b)*.5; fa=f(a); fm=f(mid); fb=f(b)
    return recurse(a,b,fa,fm,fb,piece(a,b,fa,fm,fb),tol,20)


class Oracle:
    def __init__(self, height, drive_w, pulses, sample_ps, end_ps, tolerance=2e-11):
        self.tol=tolerance
        self.sample_ps=sample_ps
        self.steady=[U[height][k]*U[-1][k]*drive_w/(C_J_K*1000*lam)
                     for k,lam in enumerate(LAM)]
        self.pulses=[(t, [U[height][k]*U[h][k]*pj*1e-12/C_J_K for k in range(N)])
                     for t,h,pj in pulses if pj and t<=end_ps]
        self.physical_grids=sorted({0,end_ps,*(t for t,_ in self.pulses)})
        self.parts=[]
        self.cumulative=[0.]
        for t,next_t in zip(self.physical_grids,self.physical_grids[1:]):
            coeff=self.state(t)
            elapsed=(next_t-t)/1e9
            self.parts.append(coeff)
            self.cumulative.append(self.cumulative[-1]+integral(
                lambda dt:rate(self.at_delta(coeff,dt)),0.,elapsed,self.tol))

    def state(self,t,include_equal=True):
        s=[w * (-math.expm1(-lam*t/1e9)) for w,lam in zip(self.steady,LAM)]
        for when,amp in self.pulses:
            if when<t or (when==t and include_equal):
                for k in range(N):
                    s[k]+=amp[k]*math.exp(-LAM[k]*(t-when)/1e9)
        return s

    def at_delta(self,state,dt_ms):
        return 85.+sum(v+(s-v)*(-math.expm1(-lam*dt_ms)) for s,v,lam in zip(self.steady,state,LAM))

    def temperature(self,t,include_equal=True):
        return 85.+sum(self.state(t,include_equal))

    def age(self,t):
        n=bisect.bisect_right(self.physical_grids,t)-1
        if t==self.physical_grids[n]:
            return self.cumulative[n]
        return self.cumulative[n]+integral(lambda dt:rate(self.at_delta(self.parts[n],dt)),
                                           0.,(t-self.physical_grids[n])/1e9,self.tol)

    def threshold(self,amount):
        lo=0; hi=self.physical_grids[-1]
        assert self.age(hi)>=amount
        while hi-lo>1:
            m=(lo+hi)//2
            if self.age(m)>=amount: hi=m
            else: lo=m
        return hi

    def held_clock(self,mode,notice_level,commit):
        # Synthetic events in the model do not cool or heat the previous interval.
        # The next grid boundary determines the bound since future NAND pulses are unknown.
        boundaries=set(range(0,commit+1,self.sample_ps)) | {commit}
        if mode=="bounded":
            boundaries.update(t for t,_ in self.pulses if t<commit)
        ts=sorted(boundaries)
        a=0.; due=None
        for t,u in zip(ts,ts[1:]):
            if mode=="sampled":
                temp=self.temperature(t,include_equal=False)
            else:
                state=self.state(t)
                till=((t//self.sample_ps+1)*self.sample_ps-t)/1e9
                temp=85.+sum(v+max(0.,(s-v)*(-math.expm1(-lam*till)))
                             for s,v,lam in zip(self.steady,state,LAM))
            r=rate(temp)
            b=a+(u-t)/1e9*r
            if due is None and b>=notice_level:
                due=t+math.ceil((notice_level-a)/r*1e9)
            a=b
        return due,a

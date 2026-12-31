"""Independent eight-node heat-chain solution in ms; integrate temperature acceleration on the actual pulse trace."""
import math
import numpy as np

MS = 10**9
N = 8
C = 1e-6
G = 0.01
THETA = (2*np.arange(N)+1)*np.pi/(2*N+1)
U = 2/np.sqrt(2*N+1)*np.sin(np.arange(1,N+1)[:,None]*THETA[None,:])
LAM = 2*(1-np.cos(THETA))*G/C/1000
STEADY = (0.02/(C*1000))*U[-1]/LAM
BASE = 85.0


def rate(temp):
    return np.exp(1.040/8.617333262145e-5*(1/358.15-1/(273.15+temp)))


class Continuous:
    def __init__(self, pulses, step, end, observations, mode):
        # Closed-form fixed-sink/free-top sine modes; no production thermal solver.
        # z is temperature above the ambient sink, in an orthonormal modal basis.
        sample = set(range(0, end+1, step))
        physical = {}
        for t,h,pj in pulses:
            if t <= end:
                physical.setdefault(t,np.zeros(N))[h] += pj*1e-12/C
        base = sorted(sample|set(observations)|set(physical)|{0,end})
        # Cap quadrature spans while keeping all physics and clock discontinuities exactly.
        extra = {k for a,b in zip(base,base[1:]) for k in range(a+125_000_000,b,125_000_000)}
        self.ts=np.array(sorted(set(base)|extra),dtype=np.int64)
        self.z=np.zeros((len(self.ts),N))
        self.before=self.z.copy()
        self.held=self.z.copy()
        z=np.zeros(N)
        r=np.ones(N)
        last=0
        for i,tick in enumerate(self.ts):
            t=int(tick)
            if t>last:
                z+=(STEADY-z)*(-np.expm1(-LAM*((t-last)/MS)))
            self.before[i]=BASE+U@z
            if t in physical:
                z+=physical[t]@U
            self.z[i]=z
            if mode=="sampled" and t in sample:
                r=rate(self.before[i])
            if mode=="bounded" and (t in sample or t in physical):
                dt=((t//step+1)*step-t)/MS
                # For each height, each mode moves monotonically toward equilibrium.
                amp=U*((STEADY-z)*(-np.expm1(-LAM*dt)))
                r=rate(BASE+U@z+np.maximum(amp,0).sum(axis=1))
            self.held[i]=r
            last=t
        self.ages={n:self.cumulative(n) for n in (8,16)}
        self.roundoff_ps=float(np.max(np.abs(self.ages[8]-self.ages[16]))*MS)
        assert self.roundoff_ps<.1, self.roundoff_ps
        d=np.diff(self.ts)/MS
        self.held_age=np.vstack((np.zeros(N),np.cumsum(self.held[:-1]*d[:,None],axis=0)))

    def cumulative(self,n):
        nodes,weights=np.polynomial.legendre.leggauss(n)
        d=np.diff(self.ts)/MS
        increments=np.zeros((len(d),N))
        for s,w in zip((nodes+1)*.5,weights*.5):
            z=self.z[:-1]+(STEADY-self.z[:-1])*(-np.expm1(-LAM*d[:,None]*s))
            increments+=w*rate(BASE+z@U.T)
        return np.vstack((np.zeros(N),np.cumsum(increments*d[:,None],axis=0)))

    def at(self,ps):
        i=np.searchsorted(self.ts,ps)
        assert self.ts[i]==ps
        return i

    def val(self,t,h,held=False):
        return float((self.held_age if held else self.ages[16])[self.at(t),h]*MS)

    def crossing(self,amount_ps,h,held=False):
        ages=(self.held_age if held else self.ages[16])[:,h]*MS
        i=np.searchsorted(ages,amount_ps)-1
        assert 0<=i<len(ages)-1
        lo=int(self.ts[i]); hi=int(self.ts[i+1])
        if held:
            return lo+math.ceil((amount_ps-ages[i])/self.held[i,h])
        nodes,ws=np.polynomial.legendre.leggauss(16)
        base=lo
        while hi-lo>1:
            mid=(hi+lo)//2
            dt=(mid-base)/MS
            v=self.z[i]+(STEADY-self.z[i])*(-np.expm1(-LAM*(dt*(nodes+1)/2)[:,None]))
            age=ages[i]+(dt*MS/2)*np.dot(ws,rate(BASE+v@U[h]))
            if age>=amount_ps:
                hi=mid
            else:
                lo=mid
        return hi

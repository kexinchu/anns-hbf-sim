"""T119. Independent baseline and physical trigger identities, no performance replay.

Run from project root in .venv. Reuse the prior verifier's SHA-checked input
loader, with no import from either simulation or its analysis code.
"""
import sys
from functools import lru_cache
from pathlib import Path
import numpy as np

E = Path('experiments/E035_refresh-slicing')
sys.path.append('experiments/E033_spann-refresh/verification')
from audit import baseline, check, checked, rows, HZ, D, K

X = 1_000_000
NT = 20_000
ND = 64
WHOLE = (20920,31720)
US = HZ // 1000


class Inputs:
    def __init__(self):
        self.timing, self.io, self.hist, self.meta, self.times = baseline()
        self.cuts = np.r_[self.meta[:,3], self.io[:,0].sum()].astype('i8')
        self.pages = np.memmap(D/'old.pages.i32','<i4','r')
        self.cum = np.vstack([np.zeros(self.hist.shape[1],'i8'),self.hist.cumsum(axis=0)])
        self.total = self.cum[-1]
        w = self.times[K+'_work']
        assert not self.meta[:,5:7].any()
        tick = lambda ms: np.floor(ms*HZ+.5).astype('i8')
        self.base_ticks = tick(self.meta[:,4]) + (
            tick(w[:,0]+w[:,3]) + tick(w[:,1]) + tick(w[:,2])).reshape(32,2).sum(1)

    @lru_cache(None)
    def trigger_map(self, seed, nb, x=X):
        """Return dict[(batch, offset)] = (page, physical block, die).

        Use the threshold crossing's within-block rank over an entire interval,
        then find its epoch, source batch, and physical page. Never consult a
        run's trigger records to pick the identities.
        """
        if not x:
            return {}
        initial = np.zeros_like(self.total)
        if seed:
            initial = (np.random.default_rng(seed).random(self.hist.shape[1])*x).astype('i8')
        reps,tail = divmod(nb,32)
        n = (initial + reps*self.total + self.cum[tail])//x
        expected = {}
        for block in np.flatnonzero(n):
            unit = int(block%NT)
            possible = int(block//NT)*256*NT + unit + NT*np.arange(256)
            for j in range(1,int(n[block])+1):
                rep,rank = divmod(j*x - initial[block] - 1,self.total[block])
                src = int(np.searchsorted(self.cum[:,block],rank,side='right') - 1)
                batch = rep*32 + src
                assert 0 <= batch < nb
                ids = self.pages[self.cuts[src]:self.cuts[src+1]]
                got = ids.searchsorted(possible)
                valid = got < len(ids)
                valid[valid] = ids[got[valid]] == possible[valid]
                assert valid.sum() == self.hist[src,block]
                idx = int(got[valid][rank-self.cum[src,block]])
                assert (batch,idx) not in expected
                expected[batch,idx] = (int(ids[idx]),int(block),unit%ND)
        assert len(expected) == n.sum()
        return expected

    def necessary_load(self):
        """Optimistic load at 34k for a trace repeated indefinitely.

        At least the busiest unit in each die must serve its own senses, plus
        all same-die exclusive maintenance. No drain or switching penalty yet.
        """
        per_unit = self.total.reshape(-1,NT).sum(0)
        by_die = [per_unit[d::ND] for d in range(ND)]
        period = 2048/34000 * 1e6
        demand = np.array([x.sum() / X for x in by_die])
        critical = np.array([x.max() * 20 for x in by_die])
        print('target 34k, period us',period,'maintenance tasks/s',demand.sum()*1e6/period)
        print('necessary foreground load max',critical.max()/period)
        for work in WHOLE:
            load = (critical+demand*work)/period
            print('us/task',work,'die-time for refresh',demand.mean()*work/period,
                  'peak necessary die load',load.max(),'most loaded die',load.argmax(),
                  'max additional excl. us/task',np.min((period-critical)/demand-work))
        print("PASS archived inputs and diagnostic lower bounds")


def main():
    src = Inputs()
    src.necessary_load()
    old = rows(Path('experiments/E033_spann-refresh/results/sweep-002/raw/events.csv'))
    ns=[]
    for seed in range(3301,3309):
        got={(int(r['batch']),int(r['idx'])): tuple(int(r[k]) for k in ('page','block','die'))
             for r in old if r['case']=='paired' and int(r['seed'])==seed and int(r['us'])==1000}
        assert got == src.trigger_map(seed,32)
        ns.append(len(got))
    print('PASS trigger identity check against E033 first 32 batches',ns)
    for n in (64,128,256,512,1024):
        counts=[len(src.trigger_map(seed,n)) for seed in (3301,3302,3303,3304)]
        print('batches',n,'seeds 3301..3304',counts)


if __name__ == '__main__':
    main()

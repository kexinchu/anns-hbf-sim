"""SLA capacity if all HBF waves return instantly, preserving GPU/software work."""
import math
from statistics import mean

import numpy as np
from sweep import BATCHES, CONF_SECONDS, DESIGNS, OUT, SEEDS, STAGES, arrivals, save_csv


def fcfs(gpu, stamps, rows):
    # With instantaneous media the oldest admitted group runs to completion.
    # max-plus FCFS recurrence, including the wait for the last query in a batch.
    work = gpu[rows]
    sums = np.cumsum(work)
    done = sums + np.maximum.accumulate(stamps[:, -1] - np.r_[0., sums[:-1]])
    trim = len(rows)//5
    delays = done[trim:] - stamps[trim:].mean(axis=1)
    retained = delays.size * stamps.shape[1]
    start = stamps[trim-1,-1]
    completed = retained*1000/(done[-1]-start)
    ratio = (stamps[-1,-1]-start)/(done[-1]-start)
    return completed, delays.mean(), delays[len(delays)//2:].mean(), ratio


def main():
    import cube
    qualified = []
    for n, batches in BATCHES.items():
        for design in DESIGNS:
            for b in batches:
                with np.load(STAGES/f"{n}m.{design}.b{b}.npz") as f:
                    data = dict(f)
                gpu = data["gpu_ms"].sum(axis=1)
                cap = 1000*b/gpu.mean()
                step = max(5,5*round(cap/1000))
                pool = []
                for k in range(1,math.ceil(1.065*cap/step)+1):
                    rate = k*step
                    both = [fcfs(gpu, *arrivals(b,rate,s,CONF_SECONDS)) for s in SEEDS]
                    if all(max(x[1:3]) <= 10 and x[3] >= .975 for x in both):
                        pool.append((rate,mean(x[0] for x in both),mean(x[1] for x in both)))
                best = max(pool, key=lambda x:x[1], default=None)
                row = dict(size_m=n,design=design,b=b,rate_step=step,gpu_capacity_qps=cap,
                           offered_qps=None,completed_qps=None,mean_ms=None)
                if best:
                    rate,qps,lat = best
                    # Validate the analytical simplification against the shared
                    # event controller at the winning load for both arrival seeds.
                    d = cube.prepare(data)
                    sims = [cube.run(d,*arrivals(b,rate,s,CONF_SECONDS),1,"zero") for s in SEEDS]
                    assert all(r["passed"] for r in sims)
                    assert abs(lat-mean(r["mean_ms"] for r in sims)) < .001
                    assert abs(qps-mean(r["completed_qps"] for r in sims)) < .1
                    row.update(offered_qps=rate,completed_qps=qps,mean_ms=lat)
                qualified.append(row)
    save_csv(OUT/"zero_limit.csv",qualified)


if __name__ == "__main__":
    main()

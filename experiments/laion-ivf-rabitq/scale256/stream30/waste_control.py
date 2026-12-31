"""At identical scan cost and arrivals, remove only prefetches never used by the final request."""
import numpy as np
from statistics import mean

from experiment import FIG, SEEDS, average, physical_trial, write_table
import media
import workload


def main():
    results=[]
    for chunk in (240,120,60):
        w=workload.load(4,chunk,"early")
        oracle=[]
        for specs,needs in zip(w["spec"],w["needs"]):
            used=np.unique(np.concatenate([a for a in needs if a is not None]))
            oracle.append([None if a is None else a[np.isin(a,used)] for a in specs])
        for name,hints in [("actual",w["spec"]),("perfect_waste_filter",oracle)]:
            d=media.prepare(w["gpu_ms"],hints,w["needs"])
            case=dict(gpu_ms=w["gpu_ms"],prepared=d)
            samples=[physical_trial(case,4,1,True,w["budget_pages"],600,s) for s in SEEDS]
            result=average(samples)
            if name=="perfect_waste_filter":assert result["wasted_pages_per_q"]==0
            results.append(dict(chunk=chunk,scenario=name,offered_qps=600,**result))
    write_table(FIG/"stream30_waste_control.csv",results)
    for r in results:
        print(r["chunk"],r["scenario"],r["mean_ms"],r["tier_GBps"],r["wasted_pages_per_q"])


if __name__=="__main__":
    main()

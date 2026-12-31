"""Re-execute selected replay operating points on the local GPU and HBF event clock."""
import argparse
import gc
import json
from types import SimpleNamespace

from live import Monitor, WORK, fixture, run_group


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", type=int)
    parser.add_argument("--designs", nargs="+", default=["fixed","feedback"])
    parser.add_argument("--policies", nargs="+", default=["natural"])
    args = parser.parse_args()
    monitor = Monitor()
    try:
        monitor.wait_idle()
        base, expected = fixture(args.size)
        for design in args.designs:
            path = WORK/"qualified"/f"{args.size}m.{design}.json"
            points = json.loads(path.read_text())["points"]
            for policy in args.policies:
                point = points[policy]
                trials = SimpleNamespace(size=args.size,design=design,policy=policy,batch=point["b"],
                                         workers=point["workers"],seconds=8.,seeds=[12933,84519])
                # Start at the stage-replay winner. Record two independent
                # trajectories at each tested load, including failed checks.
                for scale in (1., .85, .70):
                    rate = round(scale*point["offered_qps"])
                    trials.rates = [rate]
                    run_group(trials, loaded=(monitor,base,expected))
                    pattern = f"{args.size}m.{design}.{policy}.b{trials.batch}.w{trials.workers}.r{rate:g}.s*.8s.json"
                    rows = [json.loads(p.read_text()) for p in (WORK/"live").glob(pattern)]
                    assert len(rows)==2
                    gc.collect()
                    if all(r["passed"] for r in rows):
                        break
    finally:
        monitor.finish()


if __name__ == "__main__":
    main()

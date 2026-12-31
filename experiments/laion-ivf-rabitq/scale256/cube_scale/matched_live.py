"""Compare the 30M schedulers at identical arrivals with reversed order across seeds."""
from types import SimpleNamespace
import gc

from live import Monitor, fixture, run_group


def main():
    monitor = Monitor()
    try:
        monitor.wait_idle()
        base, expected = fixture(30)
        for seed, order in [(12933, ("serial","natural","paired")),
                            (84519, ("paired","natural","serial"))]:
            for design, rate in (("fixed",720),("feedback",560)):
                for policy in order:
                    args = SimpleNamespace(size=30,design=design,policy=policy,batch=4,
                                           workers=1 if policy=="serial" else 2,
                                           rates=[rate],seeds=[seed],seconds=8.)
                    run_group(args,loaded=(monitor,base,expected))
                    gc.collect()
    finally:
        monitor.finish()


if __name__ == "__main__":
    main()

"""Check a sampled thermal gate against the exact above-threshold interval of a single heat impulse."""
import argparse
import json
import math
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"tests"))
from hbf_thermal_io_contract import TAU, run, tagged

def verify(binary, root):
    above = TAU * math.log(24 / 20)
    records = {}
    for name, step, shift in (("fine", 1_000_000, 0), ("coarse_miss", 200_000_000, 0),
                              ("coarse_capture", 200_000_000, 199_000_000)):
        begin = [f"WAIT {shift-1}"] if shift else []
        commands = [*begin, "READ rolling 1 0 64", "THERM-IO", "READ rolling 1 64 64",
                    f"WAIT {4*TAU}", "THERM-IO"]
        rows, events = run(binary, root, name, 75000, commands, pulse=24_000_000, grid_ps=step)
        issue, = [int(r[2]) for r in events if r[:2] == ["NAND", "sense-issue"]]
        first_sample = (issue//step+1)*step
        expected = first_sample - issue <= above
        detected = any(r[2] == "Severe" for r in tagged(events, "THERM-MODE"))
        assert detected == expected
        assert int(tagged(rows, "THERM-IO")[-1][2]) == int(expected)
        first, second = [int(r[2]) for r in tagged(rows, "PAGE")]
        records[name] = dict(grid_ps=step, sense_ps=issue, first_post_sense_sample_ps=first_sample,
                             sampled_peak_after_sense_C=75+24*math.exp(-(first_sample-issue)/TAU),
                             severe_detected=detected, second_cache_read_ps=second-first)
    assert records["fine"]["severe_detected"] and records["coarse_capture"]["severe_detected"]
    assert not records["coarse_miss"]["severe_detected"]
    assert records["coarse_miss"]["second_cache_read_ps"] < records["fine"]["second_cache_read_ps"]
    return dict(instantaneous_peak_C=99, time_above_95C_ps=above, cases=records)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server",type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        result=verify(args.server.resolve(),Path(temp))
    if args.out:
        args.out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))

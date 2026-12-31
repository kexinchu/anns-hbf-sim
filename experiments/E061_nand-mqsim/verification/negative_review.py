"""Check that common corruptions fail the reviewer, using isolated disposable copies."""
from pathlib import Path
import argparse
import csv
import json
import shutil
import tempfile

from ledger_review import baseline, clock, rows, read, wire
from matrix_review import media


def main(run):
    old, costs = baseline()
    proof = old["input"][0]["busiest"]
    fees = costs[:32]
    src = run / "raw/p8-t2-r0"
    m = read(src / "stats.json")
    s = rows(src / "groups.csv")
    checks = []

    def expect_failure(label, fn, *args):
        try:
            fn(*args)
        except AssertionError:
            checks.append(label)
            return
        raise AssertionError("False acceptance of " + label)

    clock(m, s, fees, 0)
    media(m, "independent", 8, 2, proof)
    expect_failure("one wall tick", clock, m | {"wall_ticks": m["wall_ticks"]+1}, s, fees, 0)
    expect_failure("early ready", clock, m, [s[0] | {"ready": s[0]["last"]}, *s[1:]], fees, 0)
    expect_failure("missing fee", clock, m, s, [fees[0] | {"pre_ticks": 0}, *fees[1:]], 0)
    for name in ("nand_commands", "nand_plane_sense_ps", "nand_core_transfers", "nand_latch_evictions"):
        expect_failure(name, media, m | {name: m[name]-1}, "independent", 8, 2, proof)
    expect_failure("wrong release", media, m | {"nand_release": "core_return"}, "independent", 8, 2, proof)
    with tempfile.TemporaryDirectory() as temp:
        dst = Path(temp)
        for fname in ("bells.csv", "ack.u32"):
            shutil.copyfile(src / fname, dst / fname)
        wire.check_wire(dst, m, s, fees)
        with (dst / "ack.u32").open("r+b") as f:
            a, b = f.read(4), f.read(4)
            assert a != b
            f.seek(4)
            f.write(a)
        expect_failure("duplicate ACK", wire.check_wire, dst, m, s, fees)
        with (dst / "ack.u32").open("r+b") as f:
            f.seek(4)
            f.write(b)
        bells = rows(dst / "bells.csv")
        bells[0]["visible_ticks"] -= 1
        with (dst / "bells.csv").open("w",newline="") as f:
            writer = csv.DictWriter(f, fieldnames=bells[0])
            writer.writeheader()
            writer.writerows(bells)
        expect_failure("early bell", wire.check_wire, dst, m, s, fees)
    return checks


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    print(json.dumps(dict(rejected=main(parser.parse_args().run)), indent=2))

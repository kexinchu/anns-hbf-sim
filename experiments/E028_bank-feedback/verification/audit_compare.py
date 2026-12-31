"""T091. Cross-run checks on the preregistered grid and controls."""
import csv
import sys
from pathlib import Path

from audit import E, P, check_raw, sha
from audit_grid import check, table

V = Path(__file__).parent
G = (1024, 4096, 16384, 65536, 524288)
frozen = ("grid-001", "diag-001", "selected-001")


def pg(row):
    return int(row["P"]), int(row["grain"])


def best(rows, field):
    return max((x for x in rows if x["mean0"] <= 10 and x["mean1"] <= 10 and x["vram_gib"] <= 7),
               key=lambda r: r[field])


def published(base, primary, controls):
    def rows(name):
        with (E / "analysis" / name).open() as f:
            return [{k: v if k in ("run", "case", "kind") else float(v)
                     for k, v in r.items()} for r in csv.DictReader(f)]

    sweep = rows("sweep.csv")
    all_raw = dict(primary)
    all_raw[pg(base)] = base
    assert len(sweep) == len(all_raw) and {pg(row) for row in sweep} == all_raw.keys()
    for r in sweep:
        raw = all_raw[pg(r)]
        assert all(r[k] == v for k, v in raw.items())
        check(r, skip_pct=100 - 100 * r["wire_bytes"] / base["wire_bytes"],
              avoided_q=r["hits"] / 2048, repeat_q=r["re_sense"] / 2048,
              useful_MB_q=r["useful_bytes"] / 2048e6,
              qps_change_pct=100 * r["qps"] / base["qps"] - 100,
              bw_change_pct=100 * r["useful_gbs"] / base["useful_gbs"] - 100,
              no_wait_no_dispatch_us=r["wall_us"] - r["wait_us"] - r["scheduling_us"] - r["stall_us"])
    top = rows("best.csv")
    assert len(top) == 8 and {pg(r) for r in top} == {pg(base)} | {
        pg(best([r for r in primary.values() if r["P"] == p], "qps")) for p in P}
    assert all(row in sweep for row in top)
    kinds = ("no cache", "1 slot", "free GPU feedback", "perfect suffix")
    comparisons = rows("controls.csv")
    keys = [(*pg(r), kinds.index(r["kind"])) for r in comparisons]
    assert len(comparisons) == len(controls) and set(keys) == controls.keys()
    for key, row in zip(keys, comparisons):
        ref = primary[pg(row)]
        x = controls[key]
        assert all(x[k] == row[k] for k in x.keys() & row.keys())
        check(row, double_qps=ref["qps"], relative_to_2slot_pct=100*x["qps"]/ref["qps"]-100,
              relative_to_span_pct=100*x["qps"]/base["qps"]-100)
    print("PASS published tables", len(sweep), "main rows,", len(top), "selected,", len(controls), "controls")


def audit():
    for file in ("clock.cpp", "bank.hpp", "sim.py", "grid.json"):
        assert len({sha(E / "configs/versions" / run / file) for run in frozen}) == 1
    for file in ("bills.csv", "dispatch_cost.csv"):
        assert len({sha(check_raw(E / "results" / run / "raw" / file)) for run in frozen}) == 1
    main, diag, extra = (table(run, "grid.csv") for run in frozen)
    base, = (r for r in main if r["slots"] == 2 and r["case"] == "span")
    old, = (r for r in table("base-001", "grid.csv") if r["slots"] == 2)
    assert all(base[k] == old[k] for k in base.keys() & old.keys())
    primary = {pg(r): r for r in main if r["case"] == "feedback"}
    assert len(primary) == 35 and all(r["slots"] == 2 for r in primary.values())
    eligible = [r for r in primary.values() if r["passed"]]
    assert all(r["vram_gib"] < 7 and r["recall"] == base["recall"] for r in main + diag + extra)
    assert {pg(r) for r in primary.values() if not r["passed"]} == {(p, 1024) for p in P}
    assert all(r["mean0"] > 10 and r["mean1"] > 10 for r in primary.values() if not r["passed"])
    print("SLO", len(eligible), "eligible, baseline QPS GB/s", base["qps"], base["useful_gbs"])
    for field in ("qps", "useful_gbs", "hit_pct", "hits"):
        row = best(eligible, field)
        print(field, pg(row), row[field], "hits", int(row["hits"]), "of", int(row["supplements"]))
    success = [r for r in eligible if r["qps"] > base["qps"] and r["useful_gbs"] > base["useful_gbs"]]
    print("H041 positive-hit cases", sum(r["hits"] > 0 for r in eligible), "H042 joint winners", len(success))
    assert any(r["hits"] > 0 for r in eligible) and not success
    # A decomposition, not a replay. Eliminate dispatch, stalls and waits.
    floor = lambda r: sum(r[k+"_us"] for k in ("front", "decision", "other", "score"))
    limit = min(eligible, key=floor)
    print("minimum serial GPU us", pg(limit), floor(limit), "optimistic QPS", 64e6 / floor(limit))
    assert min(map(floor, primary.values())) > base["wall_us"]
    winners = {pg(best(eligible, f)) for f in ("qps", "useful_gbs", "hit_pct")}
    paired = winners | {(512, g) for g in G}
    expected = {(p, g, s) for p, g in paired for s in (0, 1, 2, 3)}
    expected |= {(p, 65536, 3) for p in P}
    controls = {(*pg(r), int(r["slots"])): r for r in diag + extra}
    assert len(controls) == len(diag) + len(extra) and controls.keys() == expected
    for (p, g, s), row in controls.items():
        real = primary[p, g]
        assert all(real[k] == row[k] for k in ("pages", "groups", "supplements", "surviving_refs",
                   "useful_bytes", "wire_bytes", "initial_bytes", "score_us", "other_us", "vram_gib"))
        if s == 2:
            assert row["case"] == "free" and row["decision_us"] == row["scheduling_us"] == 0
        else:
            assert row["case"] == "ablation"
            assert all(real[k] == row[k] for k in ("decision_us", "scheduling_us"))
        if s == 0:
            assert row["sense"] == row["pages"] + row["supplements"]
        if s == 3:
            assert row["hits"] == row["supplements"] and row["sense"] == row["pages"] - row["first_hits"]
    print("PASS", len(controls), "controls,", len(paired), "paired P/G, identical charges and byte counts")
    out = []
    for (p, g) in sorted(paired):
        variants = (controls[p, g, 0], controls[p, g, 1], primary[p, g], controls[p, g, 3], controls[p, g, 2])
        no_cache, _, two, _, _ = variants
        assert no_cache["re_sense"] - two["re_sense"] == two["hits"]
        for label, row in zip(("off", "one", "two", "perfect", "free"), variants):
            out.append(dict(P=p, grain=g, cache=label, qps=row["qps"], useful_gbs=row["useful_gbs"],
                            hits=int(row["hits"]), supplements=int(row["supplements"]), repeat=int(row["re_sense"]),
                            wall_us=row["wall_us"], mean0=row["mean0"], mean1=row["mean1"], passed=int(row["passed"])))
        if (p, g) in winners:
            print(p, g, "off one two perfect free", *[(round(x["qps"], 1), int(x["hits"])) for x in variants])
    file = V / "audit_compare.csv"
    if "--write" in sys.argv:
        with file.open("x", newline="") as f:
            writer = csv.DictWriter(f, list(out[0]))
            writer.writeheader()
            writer.writerows(out)
    with file.open() as f:
        assert list(csv.DictReader(f)) == [{k: str(v) for k, v in row.items()} for row in out]
    published(base, primary, controls)


if __name__ == "__main__":
    audit()

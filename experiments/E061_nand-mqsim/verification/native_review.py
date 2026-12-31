"""T226 independent reconstruction of native MQSim microtrace decisions from arrivals."""
from collections import defaultdict
import argparse
import json
from pathlib import Path
import struct
from boundary_review import audit, by_id, page
from ledger_review import read, sha

EMPTY = 2**64 - 1
COMMON = {"cold", "same_plane", "shared_core", "separate_core", "different_row",
          "same_row", "no_lookahead"}
DIFFER = {"hot", "independent", "strict"}
TESTS = COMMON | DIFFER | {"mixed"}


def submitted(path):
    result = []
    for line in (path / "fixture.txt").read_text().splitlines():
        *fields, op = line.split()
        assert op in "RPE"
        rec = dict(zip(("id", "arrival", "die", "lane", "block", "row", "group"),
                       map(int, fields), strict=True))
        result.append(dict(**rec, op=op))
    assert [r["id"] for r in result] == list(range(1, len(result)+1))
    assert all(a["arrival"] < b["arrival"] for a, b in zip(result, result[1:]))
    return result


def predict(records, tr):
    """Ignore the submitted bundles. Build groups from the ready set and replay metadata."""
    queues = defaultdict(list)
    for r in records:
        assert 0 <= r["die"] < 4 and 0 <= r["lane"] < 32
        assert 0 <= r["block"] < 2 and 0 <= r["row"] < 256
        queues[r["die"]].append(r)
    outputs, group_ids = {}, []
    for queue in queues.values():
        state = {}
        free = 0
        while queue:
            head = queue[0]
            start = max(free, head["arrival"])
            selected, lanes = [], set()
            for r in queue:
                if r["arrival"] > start:
                    break
                if selected and (head["op"] != "R" or r["op"] != "R" or
                                 r["row"] != head["row"] or r["lane"] in lanes):
                    continue
                selected.append(r)
                lanes.add(r["lane"])
            members = tuple(r["id"] for r in selected)
            group_ids.append(members)
            assert members == tuple(r["id"] for r in records if r["group"] == head["group"])
            free = start + dict(R=tr*10**6, P=100_000_000, E=1_000_000_000)[head["op"]]
            for r in selected:
                key = r["lane"], r["block"], r["row"]
                if r["op"] == "P":
                    state[key] = r["id"]
                if r["op"] == "E":
                    state = {k:v for k,v in state.items() if k[:2] != key[:2]}
                outputs[r["id"]] = dict(id=r["id"], start=start, ready=free,
                                        width=len(members), lpa=state.get(key, EMPTY))
            queue = [r for r in queue if r["id"] not in members]
    return [outputs[i+1] for i in range(len(records))], sorted(group_ids)


def read_case(path, name, tr):
    requests = submitted(path)
    expected, groups = predict(requests, tr)
    native = by_id(path / "native.csv")
    assert native == expected, (name, tr, native, expected)
    info = dict(case=name, tr_us=tr, requests=len(native), native_commands=len(groups))
    if name == "mixed":
        assert "".join(r["op"] for r in requests) == "PRRERPR"
        assert by_id(path / "eventlab.csv") == expected
        assert [r["lpa"] for r in native] == [1, EMPTY, 1, EMPTY, EMPTY, 6, 6]
        return dict(**info, eventlab_ops=len(expected))
    assert all(r["op"] == "R" for r in requests)
    spacing = 1_000_000 if name == "hot" else 1000
    addresses = [page(0, r["die"], r["lane"], r["block"], r["row"]) for r in requests]
    expected_sq = b"".join(struct.pack("<4I", p // 16 * 64, i, 64, 1) for i,p in enumerate(addresses))
    assert expected_sq == (path / "commands0.bin").read_bytes()
    mode = "multiplane" if name in {"same_row", "different_row", "no_lookahead"} else "independent"
    width = 1 if name == "strict" else 8
    records, m = audit(path, addresses, width, tr, mode)
    assert m["nand_mode"] == mode and m["parallel"] == width and m["tr_us"] == tr
    assert m["issue_ps"] == spacing
    delta = []
    sg_groups = defaultdict(list)
    for i, (r, n, t) in enumerate(zip(requests, native, records, strict=True)):
        assert r["arrival"] == 23064 + i*spacing == t["accepted"]
        assert (t["die"], t["lane"], t["block"], t["media_row"]) == (
            r["die"], r["lane"], r["block"], r["row"])
        assert t["handoff"] == t["offer"] == 1 + i*spacing
        if t["kind"] == "miss":
            sg_groups[t["command"]].append(t["id"])
            delta.append(t["sense"] - n["start"])
            assert t["media"] - n["ready"] == delta[-1]
    if name in COMMON:
        assert sorted(tuple(g) for g in sg_groups.values()) == groups
        assert delta == [0] * len(native)
        if name == "shared_core":
            assert records[1]["core_start"] - native[1]["ready"] == 31000
        if name == "separate_core":
            assert records[1]["core_start"] == native[1]["ready"]
        return dict(**info, equal_cold_records=len(native))
    if name == "hot":
        assert [t["kind"] for t in records] == ["miss"] + ["join"]*(tr-1) + ["hit"]
        assert len(groups) == tr+1 and len(sg_groups) == 1 and delta == [0]
        return dict(**info, shared_sense_requests=tr)
    assert delta == [0, 34000 if name == "strict" else 1000 - tr*1_000_000]
    return dict(**info, sense_start_delta_ps=delta)


def review(raw):
    expected = {f"{name}-{tr}" for tr in (2,3,4) for name in TESTS}
    assert {p.parent.name for p in raw.glob("*/fixture.txt")} == expected
    entries = [read_case(raw / f"{name}-{tr}", name, tr) for tr in (2,3,4) for name in sorted(TESTS)]
    reference = read(raw / "cases.json")
    assert len(reference) == len(entries) == 33
    for e in entries:
        row, = [r for r in reference if r["case"] == e["case"] and r["tr_us"] == e["tr_us"]]
        assert row["requests"] == e["requests"] and row["native_commands"] == e["native_commands"]
        assert row["expected_difference"] == (e["case"] in DIFFER)
    return dict(cases=len(entries), sha256=sha(raw / "cases.json"),
                equal_cold_records=sum(x.get("equal_cold_records",0) for x in entries),
                mixed_ops=sum(x.get("eventlab_ops",0) for x in entries),
                native_operations=sum(x["requests"] for x in entries), entries=entries)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    print(json.dumps(review(parser.parse_args().raw), indent=2))

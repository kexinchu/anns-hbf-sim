"""Audit archived q0 FTL media, local addresses, full-block service time and staging costs."""
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAGE = 4096


def check(arm):
    data = json.loads((HERE / (arm + ".json")).read_text())
    expected = json.loads((HERE.parent / "sift-hbf" / (arm + "-x0.json")).read_text())["results"][0]
    image = data["image"]
    total_returned = 256 if arm == "ivf" else 832
    grid = json.loads((HERE / (arm + "-media-grid.json")).read_text())
    assert grid["server_sha256"] == data["server_sha256"] and grid["reference"] == arm + ".json"
    base_run = data["cases"]["ocp-cecc"]
    _, base_program, base_erase = data["media_timing_ps"]
    all_runs = [(name,name,row,base_program,base_erase) for name,row in data["cases"].items()]
    assert {(s["tprog_ps"],s["terase_ps"]) for s in grid["sweep"]} == {
        (75000000,100000000),(100000000,100000000),(100000000,2000000000)}
    for s in grid["sweep"]:
        prog, erase, row = s["tprog_ps"], s["terase_ps"], s["result"]
        delta = row["query_response_ps"] - base_run["query_response_ps"]
        assert delta == row["ftl"]["programs"]*(prog-base_program) + row["ftl"]["erases"]*(erase-base_erase)
        all_runs.append((f"ocp-{prog}-{erase}","ocp-cecc",row,prog,erase))
    cases = {}
    for key, name, run, program_ps, erase_ps in all_runs:
        artifact = (HERE / run["ledger"]).read_bytes()
        assert hashlib.sha256(artifact).hexdigest() == run["ledger_sha256"]
        rows = [line.split() for line in gzip.decompress(artifact).decode().splitlines()]

        def tagged(kind):
            return [[int(x) for x in r[1:]] for r in rows if r[0] == kind]

        def intervals(op):
            def side(action):
                events = [(int(r[3]), int(r[2]), tuple(map(int, r[4:]))) for r in rows if r[:2] == ["NAND", action]]
                by_id = {ident: (tick, addr) for ident, tick, addr in events}
                assert len(by_id) == len(events)
                return by_id

            begin, end = side(op + "-issue"), side(op + "-finish")
            assert begin.keys() == end.keys()
            ordered = []
            for ident, (start, coord) in begin.items():
                stop, terminal = end[ident]
                assert coord == terminal and stop >= start
                ordered.append((start, stop, coord))
            return sorted(ordered)

        assert run["answer"] == expected["answer"] and run["top10_hits"] == expected["hits"]
        assert run["returned_pages"] == total_returned and run["returned_bytes"] == total_returned * PAGE
        assert run["frontiers"] == len(expected["frontier_digests"])
        issue, complete = tagged("FG-ISSUE"), tagged("FG-COMPLETE")
        completions = {ident: (addr, size, end) for ident, addr, size, end in complete}
        assert len(completions) == len(issue) == total_returned + len(image["target_mapped"])
        assert all(completions[i][:2] == (a,n) and n == PAGE and completions[i][2] >= tick
                   for i,a,n,tick in issue)
        assert sum(completions[i][2] <= run["query_response_ps"] for i, *_ in issue) == total_returned
        assert run["query_response_ps"] == run["drained_ps"]
        assert run["payload_sha256"] == base_run["payload_sha256"]
        programs, erases = intervals("program"), intervals("erase")
        assert len(programs) == run["ftl"]["programs"] and len(erases) == run["ftl"]["erases"]
        stage = run["staging"]
        burst = stage["burst_bytes"]
        assert stage["foreground_bursts"] == 2 * total_returned * (PAGE // burst)
        assert sum(stage["per_lane_bursts"]) * burst == (
            total_returned*2 + 2*run["ftl"]["copy_reads"] + (len(programs) if name.startswith("ocp") else 0)
        ) * PAGE
        if name.endswith("control"):
            assert not tagged("START") and not tagged("COMMIT") and not tagged("CECC-HOST") and not programs and not erases
            continue
        [(target, generation, start)] = tagged("START")
        [(published, new_generation, commit)] = tagged("COMMIT")
        [(alert_id, logical, status, detail, notice)] = tagged("CECC-HOST")
        assert completions[alert_id][0] == image["target"] * PAGE and (status, detail) == (5,2)
        assert target == published == logical == image["source_zero"] and (generation, new_generation) == (0,1)
        assert notice <= start < commit <= run["drained_ps"]
        [(erase_begin, erase_end, coord)] = erases
        assert coord[-1] == 0 and erase_end <= programs[0][0]
        assert programs[-1][1] <= commit
        assert all(prev[1] <= nxt[0] for prev,nxt in zip(programs, programs[1:]))
        assert all(row == (*coord[:-1],j) for j,(_,_,row) in enumerate(programs))
        assert tuple(run["exported_mapping"][2:6]) == coord[:4]
        assert (erase_end - erase_begin) == erase_ps
        active = sum(b-a for a,b,_ in programs)
        assert all(b-a == program_ps+256000 for a,b,_ in programs)
        if name.startswith("ocp"):
            [(dies,banks,npage,r4,stride)] = tagged("OCP-REPLAY-GEOMETRY")
            assert r4*64 == PAGE and stride == dies*banks and npage == len(programs)
            channels = image["page_stride"] // stride
            # Compute the actual failed 64-byte channel address, then use the
            # specification's div/mod expressions (not the simulator's mapper).
            failed_channel = image["target"] % channels
            a1 = (image["target"]//channels)*r4
            l1 = a1//r4
            l2 = (l1//(dies*banks*npage))*(dies*banks*npage) + l1%(dies*banks)
            writes, outcomes = tagged("OCP-REPLAY-WRITE"), tagged("OCP-PROGRAM")
            assert len(writes) == len(outcomes) == npage
            for i,(w,p,(beg,end,phys)) in enumerate(zip(writes,outcomes,programs,strict=True)):
                assert w[:4] == [target,failed_channel,l2+i*stride,PAGE]
                assert p == [target,failed_channel,l2+i*stride,i,end] and start <= w[4] <= beg
            assert tuple(data["cases"]["ocp-control"]["exported_mapping"][2:6]) == coord[:4]
            assert run["ftl"]["copy_reads"] == run["ftl"]["copy_senses"] == 0
            # No query read is issued to this channel/die while the host owns it for maintenance.
            assert not any(start < tick < commit and (addr//PAGE)%channels == failed_channel
                           and ((addr//PAGE)//channels//banks)%dies == coord[1] for _,addr,_,tick in issue)
        cases[key] = dict(source_block=target,programs=len(programs),host_notice_to_start_ps=start-notice,
                           maintenance_ps=commit-start,erase_active_ps=erase_end-erase_begin,
                           program_intervals_ps=active,other_maintenance_ps=commit-start-active-(erase_end-erase_begin),
                           last_query_page_ready_ps=run["query_response_ps"],offline_payload_sha256=run["payload_sha256"])
        assert cases[key]["other_maintenance_ps"] >= 0
    return dict(server=data["server_sha256"], checked_cases=len(all_runs), maintenance=cases)


if __name__ == "__main__":
    summary = {arm: check(arm) for arm in ("ivf","graph")}
    assert summary["ivf"]["server"] == summary["graph"]["server"]
    print(json.dumps(summary, indent=2))

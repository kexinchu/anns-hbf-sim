"""Cross-check time-triggered HBF refresh with an independent age integral."""
import argparse
from decimal import Decimal, ROUND_CEILING, localcontext
import json
import os
from pathlib import Path
import subprocess
import tempfile

from hbf_ftl_anns_closure import Media, PAGE


LIFE = 5_000_000_000
REFERENCE = 85_000
ACTIVATION = 1040


def wait_until(media, tick):
    assert tick > media.now
    media.command(f"WAIT {tick - media.now - 1}")
    assert media.now == tick


def image(root, pages):
    addresses, data = root / "pages.txt", root / "pages.bin"
    addresses.write_text("".join(f"{p}\n" for p in pages))
    data.write_bytes(b"".join(bytes([p % 251 + 1]) * PAGE for p in pages))
    return addresses, data


def events(path, label):
    return [tuple(map(int, fields[1:])) for line in path.read_text().splitlines()
            if (fields := line.split())[0] == label]


def warm_notice(mid, life, hot_mc):
    with localcontext() as ctx:
        ctx.prec = 45
        ref = Decimal("273.15") + Decimal(REFERENCE) / 1000
        hot = Decimal("273.15") + Decimal(hot_mc) / 1000
        rate = (Decimal(ACTIVATION) / 1000 / Decimal("0.00008617333262145") * (1 / ref - 1 / hot)).exp()
        remaining = (Decimal(life - mid) / rate).to_integral_value(rounding=ROUND_CEILING)
    return mid + int(remaining)


def test_hot_die(binary, root):
    trace = root / "thermal.trace"
    pages, data = image(root, (0, 32, 64, 96))
    hot = warm_notice(LIFE // 2, LIFE, 95_000)
    with Media(binary, pages, data, 0, pool=1, retention=(LIFE, REFERENCE, ACTIVATION), trace=trace) as media:
        wait_until(media, LIFE // 2)
        media.command("TEMP 0 1 95000")
        wait_until(media, hot - 1)
        assert media.retention_counts()["notices"] == 0
        wait_until(media, hot)
        assert media.retention_counts()["notices"] == 1
        assert media.counts()["inflight"] == 1 and media.page_generation(32) == 0
        media.command("DRAIN")
        assert media.page_generation(32) == 1 and media.page_generation(0) == 0
        assert media.counts()["inflight"] == 0
        media.command("TEMP 0 1 85000")
        wait_until(media, LIFE - 1)
        assert media.retention_counts()["notices"] == 1
        wait_until(media, LIFE)
        assert media.retention_counts()["notices"] == 2
        media.command("DRAIN")
        assert media.retention_counts() == dict(notices=2, retention_refreshes=2, disturb_refreshes=0, both_refreshes=0)
        assert media.page_generation(0) == 1
        for p, record in media.fetch_pages([0, 32, 64, 96], 0, 64).items():
            assert record == bytes([p % 251 + 1]) * 64
        assert media.requests == 4
    assert events(trace, "RET-DUE") == [(32, 1, hot), (0, 0, LIFE)]
    assert events(trace, "START") == [(32, 0, hot), (0, 0, LIFE)]
    return dict(heat_step_ps=LIFE // 2, heated_die_notice_ps=hot, reference_die_notice_ps=LIFE)


def test_mixed_trigger(binary, root):
    trace = root / "mixed.trace"
    pages, data = image(root, (0, 64))
    with Media(binary, pages, data, 2, retention=(LIFE, REFERENCE, ACTIVATION), trace=trace) as media:
        media.fetch_pages([0], 0, 64)
        wait_until(media, LIFE - 1_000_000)
        media.fetch_pages([64], 0, 64)  # starts sensing before the age notice, completes after it
        assert media.page_generation(0) == 0 and media.counts()["inflight"] == 1
        media.command("DRAIN")
        assert media.page_generation(0) == 1 and media.counts()["refreshes"] == 1
        assert media.retention_counts() == dict(notices=1, retention_refreshes=1, disturb_refreshes=1, both_refreshes=1)
    assert events(trace, "RET-DUE") == [(0, 0, LIFE)]
    assert events(trace, "START")[0][2] > LIFE


def test_copy_age(binary, root):
    trace = root / "copy.trace"
    pages, data = image(root, (0, 64))
    with Media(binary, pages, data, 0, retention=(LIFE, REFERENCE, 0), trace=trace) as media:
        wait_until(media, LIFE)
        media.command("DRAIN")
        # The streaming trace can still be buffered until process termination.
        first_commit = media.now
        wait_until(media, first_commit + LIFE - 1)
        assert media.retention_counts()["notices"] == 2
        media.command("DRAIN")
        assert media.page_generation(0) == 2
        second_commit = media.now
        media.send("RET-LATE")
        _, measured_count, measured_late, measured_max = media.receive()
    notice = events(trace, "RET-DUE")[1][2]
    first_program = next(int(f[2]) for line in trace.read_text().splitlines()
                         if (f := line.split())[:2] == ["NAND", "program-finish"])
    assert notice == first_program + LIFE < first_commit + LIFE
    assert (int(measured_count), int(measured_late), int(measured_max)) == (
        2, 2, max(first_commit - LIFE, second_commit - first_program - LIFE))
    return dict(second_notice_ps=notice, first_program_ps=first_program, first_commit_ps=first_commit)


def test_reference_day(binary, root):
    pages, data = image(root, (0,))
    day = 86_400 * 10**12
    with Media(binary, pages, data, 0, retention=(day, REFERENCE, ACTIVATION)) as media:
        assert media.fetch_pages([0], 0, 64)[0] == b"\x01" * 64
        wait_until(media, day - 1)
        assert media.retention_counts()["notices"] == 0
        wait_until(media, day)
        media.command("DRAIN")
        assert media.retention_counts()["retention_refreshes"] == 1 and media.page_generation(0) == 1
        assert media.fetch_pages([0], 0, 64)[0] == b"\x01" * 64
        media.send("HBM-EPOCHS")
        assert media.receive() == ["HBM-EPOCHS", "1"]
    return day


def test_retention_lead(binary, root):
    lead = 200_000_000
    result = {}
    for name, addresses, hot in (("single", (0,), False), ("backlog", (0, 2, 4), False),
                                 ("heated", (0, 2), True)):
        pages, data = image(root, addresses)
        trace = root / f"lead-{name}.trace"
        notice = warm_notice(0, LIFE - lead, 95_000) if hot else LIFE - lead
        command = [binary, str(pages), "--ftl", "0", "2", "2", "2720000", "20000000", "100000000",
                   "--pool", "1", "--retention", str(LIFE), str(REFERENCE), str(ACTIVATION),
                   "--retention-lead", str(lead)]
        env = {**os.environ, "HBF_PAYLOAD_IMAGE": str(data), "HBF_FTL_TRACE": str(trace)}
        script = "TEMP 0 0 95000\n" if hot else ""
        script += f"WAIT {notice - 2}\nRET\nWAIT 0\nRET\nDRAIN\nRET-LATE\nQUIT\n"
        run = subprocess.run(command, env=env, input=script, capture_output=True, check=True, text=True, timeout=10)
        notices = [int(row.split()[1]) for row in run.stdout.splitlines() if row.startswith("RET ")]
        commits = [tick for _, _, tick in events(trace, "COMMIT")]
        assert notices == [0, len(addresses)] and len(commits) == len(addresses)
        with localcontext() as ctx:
            ctx.prec = 45
            rate = Decimal(1)
            if hot:
                rate = (Decimal("1.04") / Decimal("0.00008617333262145") *
                        (1 / Decimal("358.15") - 1 / Decimal("368.15"))).exp()
            overrun = [max(0, int((rate * t - LIFE).to_integral_value(rounding=ROUND_CEILING))) for t in commits]
        measured = tuple(map(int, run.stdout.splitlines()[-1].split()[1:]))
        assert measured == (len(commits), sum(t > 0 for t in overrun), max(overrun))
        result[name] = dict(copies=measured[0], late=measured[1], worst_equivalent_ps=measured[2])
    assert result["single"]["late"] == 0 and result["backlog"]["late"] == 2 and result["heated"]["late"] > 0
    # Eligibility can pass while copying the new two-page destination even
    # though the hard lifetime has ample margin at publication.
    pages, data = image(root, (0, 64))
    env = {**os.environ, "HBF_PAYLOAD_IMAGE": str(data)}
    command[-1] = str(LIFE - 5_000_000)
    run = subprocess.run(command, env=env, input="WAIT 4999999\nDRAIN\nRET-LATE\nQUIT\n",
                         text=True, capture_output=True, check=True, timeout=10)
    assert run.stdout.splitlines()[-1] == "RET-LATE 1 0 0"
    pages, data = image(root, (0,))
    trace = root / "disturb-late.trace"
    with Media(binary, pages, data, 1, retention=(LIFE, REFERENCE, 0), trace=trace) as media:
        wait_until(media, LIFE - 10_000_000)
        media.fetch_pages([0], 0, 64)
        media.command("DRAIN")
        assert media.retention_counts() == dict(notices=0, retention_refreshes=0, disturb_refreshes=1, both_refreshes=0)
        media.send("RET-LATE")
        assert media.receive() == ["RET-LATE", "1", "1", str(media.now - LIFE)]
        assert media.now > LIFE
        result["disturb_overrun_ps"] = media.now - LIFE
    for invalid in (["--retention-lead", "0"], ["--retention", "100", "85000", "0", "--retention-lead", "100"]):
        failed = subprocess.run(command[:9] + invalid, text=True, capture_output=True, timeout=10)
        assert failed.returncode != 0 and "retention lead" in failed.stderr, failed
    return result


def test_recurring_patrol(binary, root):
    pages, data = image(root, (0, 2, 64))
    trace = root / "overload.trace"
    life = 50_000_000
    command = [binary, str(pages), "--ftl", "0", "2", "2", "2720000", "20000000", "100000000",
               "--pool", "1", "--retention", str(life), str(REFERENCE), "0"]
    env = {**os.environ, "HBF_PAYLOAD_IMAGE": str(data), "HBF_FTL_TRACE": str(trace)}
    # Pages 0 and 64 share a block, page 2 shares their die. All three
    # demands arrive while the saturated patrol owns that die.
    reads = " ".join(f"{p * PAGE} 64" for p in (0, 2, 64))
    run = subprocess.run(command, env=env, input=f"WAIT {life - 1}\nREAD bank 3 {reads}\nQUIT\n",
                         text=True, capture_output=True, check=True, timeout=10)
    fields = [line.split() for line in run.stdout.splitlines()]
    received = {int(addr) // PAGE: bytes.fromhex(payload) for op, addr, size, tick, payload in
                (row for row in fields if row[0] == "PAGE")}
    assert received == {p: bytes([p + 1]) * 64 for p in (0, 2, 64)}
    assert fields[-1][0] == "READ" and int(fields[-1][-1]) == 1
    # For every fair admission check source freshness, a publication since
    # the previous grant, and absence of overlapping same-die migration.
    overdue, active, grants, published = set(), False, [], False
    for line in trace.read_text().splitlines():
        row = line.split()
        if row[0] == "RET-DUE":
            overdue.add(int(row[1]))
        elif row[0] == "START":
            assert not active
            active = True
        elif row[0] == "COMMIT":
            assert active
            active, published = False, True
            overdue.discard(int(row[1]))
        elif row[0] == "PATROL-TURN":
            _, lane, page, tick = row
            assert not active and published and overdue and int(lane) == 0
            assert (0 if int(page) == 64 else int(page)) not in overdue
            published = False
            grants.append(int(page))
    assert sorted(grants) == [0, 2, 64]
    command[-3] = str(LIFE)
    normal = subprocess.run(command, env=env, input=f"WAIT {LIFE - 1}\nREAD bank 1 0 64\nQUIT\n",
                            text=True, capture_output=True, check=True, timeout=10)
    commits = events(trace, "COMMIT")
    ready = next(int(row.split()[3]) for row in normal.stdout.splitlines() if row.startswith("PAGE "))
    assert len(commits) == 2 and ready > commits[-1][2] and not events(trace, "PATROL-TURN")
    # A destination whose oldest page has already expired by publication
    # cannot offer a valid read even with fair admission.
    command[-3] = "1000"
    failed = subprocess.run(command, env=env, input="WAIT 999\nREAD bank 1 0 64\n",
                            text=True, capture_output=True, timeout=10)
    assert failed.returncode and "destination retention expired during migration" in failed.stderr, failed
    return dict(requests=len(grants), last_completion_ps=int(fields[-1][1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        hot = test_hot_die(args.server, root)
        test_mixed_trigger(args.server, root)
        age = test_copy_age(args.server, root)
        day = test_reference_day(args.server, root)
        overload = test_recurring_patrol(args.server, root)
        lead = test_retention_lead(args.server, root)
    report = dict(hot=hot, copy_age=age, day_ps=day, deduplicated_read_disturb=True, recurring_patrol=overload,
                  retention_lead=lead)
    if args.out:
        with args.out.open("x") as out:
            json.dump(report, out, indent=2)
            out.write("\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()

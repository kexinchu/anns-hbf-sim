"""Factor bank release and bus service in a disposable copy of the native EventLab driver."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from replay import digest, eventlab, prepare


ORIGINAL = """                schedule(core_transfer(bank),EventPhase::Completion,[this,op,fill,bank,ticket] {
                cache_.finish_fill(fill); reads_.finish_read(op.id);
                runtime_.release(bank,ticket);
                if(statistics_sink_)statistics_sink_->observe(StatBankOperationFinished{ticket,events_.now()});
                notify_bank(bank); notify_cache(bank);
                emit("sense-finish",bank.channel,ticket,op.physical); request_pump(bank.channel);
                });"""
ALTERNATIVE = """                if (!audit_in_transit.insert(audit_page(op.physical)).second) throw std::logic_error("duplicate in-transit page");
                const Tick buffer_ready = core_transfer(bank);
                runtime_.release(bank,ticket);
                if(statistics_sink_)statistics_sink_->observe(StatBankOperationFinished{ticket,events_.now()});
                notify_bank(bank); request_pump(bank.channel);
                schedule(buffer_ready,EventPhase::Completion,[this,op,fill,bank,ticket] {
                    if (audit_in_transit.erase(audit_page(op.physical)) != 1) throw std::logic_error("missing in-transit page");
                    cache_.finish_fill(fill); reads_.finish_read(op.id);
                    notify_cache(bank);
                    emit("sense-finish",bank.channel,ticket,op.physical); request_pump(bank.channel);
                });"""


def replace_once(text, old, new):
    assert text.count(old) == 1
    return text.replace(old, new)


def early_driver(body):
    body = replace_once(body, ORIGINAL, ALTERNATIVE)
    body = replace_once(body, "#include <algorithm>\n\nnamespace hbf_eventlab {", """#include <algorithm>

namespace hbf_eventlab {
// Each standalone run has one DeviceDriver. The two-slot BankCache keeps the physical
// data and references. The stage directory only identifies pending transfers; it avoids
// issuing another physical sense for the remaining 64 B fragments of the same page.
static auto audit_page(PhysicalNandAddress p) { return std::tuple{p.channel,p.die,p.bank,p.block,p.page}; }
static std::set<decltype(audit_page(PhysicalNandAddress{}))> audit_in_transit;""")
    body = replace_once(body, "            if(prior_sense(t,bank,prior_probes))", """            if(audit_in_transit.contains(audit_page(*p.target))) {
                wait(t,{bank_wait(WaitReason::CacheSpace,bank)}); continue;
            }
            if(prior_sense(t,bank,prior_probes))""")
    # A follower of an already-sensed page has already had its array arbitration
    # decision. Retain the original prior-sense order among all unsensed pages.
    marker = "const auto& older=*pointer;\n        if(!older.read || older.cache_pending || older.accepted_sequence>=t.accepted_sequence) continue;"
    body = replace_once(body, marker, marker + "\n        if(audit_in_transit.contains(audit_page(capacity_.inspect(older.input.command.address)))) continue;")
    return body


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="Release CMake build with prepared EventLab")
    parser.add_argument("baseline", type=Path, help="original paired EventLab/FlashLab result")
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    build = args.build.resolve()
    lib = build / "eventlab/libhbf_eventlab.a"
    includes = build / "eventlab-overlay/include"
    current = build / "eventlab-overlay/src/runtime/device_driver.cpp"
    frontend = here / "eventlab_arrivals.cpp"
    original = json.loads(args.baseline.read_text())
    assert original["eventlab_library_sha256"] == digest(lib)
    assert original["probe_source_sha256"] == digest(frontend)
    assert (includes / "hbf_eventlab/runtime/device_driver.hpp").is_file()
    report = dict(parent_measurement_sha256=digest(args.baseline), original_driver_sha256=digest(current),
                  eventlab_library_sha256=digest(lib), offer_intervals_ns=[4096, 64, 0],
                  note="A/B within EventLab at fixed arrivals, transfer reservation, two-slot buffering and actual page response after delivery. A releases the bank on transfer completion. B releases it at sense completion, coalesces still-arriving fragments of an in-transit page and applies cold-sense ordering to unsensed pages. Each page still incurs exactly one physical sense. FlashLab remains at its original settings.",
                  core_rates_bytes_per_ns=[16, 32, 0], zero_rate="ideal zero-time core link", traces={})
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        alternative = tmp / "device_driver_early.cpp"
        alternative.write_text(early_driver(current.read_text()))
        report["alternative_driver_sha256"] = digest(alternative)
        # The temporary driver owns DeviceDriver's definitions at link time.
        # Its original object is never extracted from the unchanged archive.
        alt_obj = tmp / "device_driver_early.o"
        subprocess.run(["c++","-O3","-DNDEBUG","-std=c++20","-I"+str(includes),"-I"+str(current.parent),"-c",
                        str(alternative),"-o",str(alt_obj)],check=True)
        probes = {}
        for rate in (16, 32, 0):
            probe = tmp / f"probe_{rate}.cpp"
            body = replace_once(frontend.read_text(), "config.core_bytes_per_ns = 16;",
                                f"config.core_bytes_per_ns = {rate};")
            body = replace_once(body, "core_transfers != senses",
                                f"core_transfers != {'senses' if rate else '0'}")
            probe.write_text(body)
            for release in ("after_transfer", "after_sense"):
                exe = tmp / f"probe_{rate}_{release}"
                objects = [str(alt_obj)] if release == "after_sense" else []
                subprocess.run(["c++", "-O2", "-std=c++20", "-I"+str(includes),
                                str(probe), *objects, str(lib), "-o", str(exe)], check=True)
                probes[release,rate] = exe
        for arm in ("ivf", "graph-exact"):
            src = here.parent / "laion-hbf-page-cross-model" / arm / "page-pairs.csv.gz"
            assert original["traces"][arm]["fixture_sha256"] == digest(src)
            _, compact = prepare(src)
            references = {p["interval_ns"]:p for p in original["traces"][arm]["points"]}
            def run(key):
                interval, mode, rate = key
                arrivals = np.arange(len(compact), dtype="int64") * interval
                ready, observed = eventlab(probes[mode,rate], tmp, compact, arrivals,
                                           f"{arm}_{interval}_{mode}_{rate}", core_rate=rate)
                if rate == 16 and mode == "after_transfer":
                    assert observed == references[interval]["eventlab"]
                return key, ready, observed
            keys = [(i,m,r) for i in (4096,64,0) for r in (16,32,0) for m in ("after_transfer","after_sense")]
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                findings = {k:(done,stats) for k,done,stats in pool.map(run, keys)}
            results = []
            for interval in (4096,64,0):
                f = references[interval]["flashlab"]
                controls = {}
                for rate in (16,32,0):
                    late, early = [findings[interval,mode,rate] for mode in ("after_transfer","after_sense")]
                    if interval == 4096 or rate == 0:
                        np.testing.assert_array_equal(late[0],early[0])
                    controls[str(rate)] = dict(after_transfer=late[1], after_sense=early[1],
                            p99_early_minus_late_ns=early[1]["page_response_ns"]["p99"]-late[1]["page_response_ns"]["p99"],
                            span_early_minus_late_ns=early[1]["span_ns"]-late[1]["span_ns"],
                            p99_early_minus_flashlab_ns=early[1]["page_response_ns"]["p99"]-f["page_response_ns"]["p99"])
                results.append(dict(interval_ns=interval, flashlab_baseline=f, local_controls=controls))
            report["traces"][arm] = results
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()

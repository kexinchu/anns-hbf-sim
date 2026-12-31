"""Check every configured CTest name against completed build-specific regression logs."""
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AUDIT = ROOT / "build/hbf-ftl-audit"
CTEST = ROOT / ".venv/bin/ctest"
CASES = {"debug": (ROOT / "build", "Debug", "ON"),
         "on": (AUDIT / "read-error-build", "Release", "ON"),
         "off": (AUDIT / "powered-scan-build", "Release", "OFF")}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def collect(name, directory, build, index):
    cache = (directory / "CMakeCache.txt").read_text()
    assert f"CMAKE_BUILD_TYPE:STRING={build}" in cache
    assert f"ANNS_DEVICE_INDEX:STRING={index}" in cache
    listed = json.loads(subprocess.check_output([CTEST, "--test-dir", directory, "--show-only=json-v1"]))
    tests = {t["name"] for t in listed["tests"]}
    assert len(tests) == len(listed["tests"])
    source = (AUDIT / f"dual-{name}-tests.log").read_bytes()
    contents = source.decode()
    rows = re.findall(r"^\s*(\d+)/(\d+) Test\s+#\d+:\s+([\w.-]+)\s+\.+\s+Passed\s", contents, re.MULTILINE)
    assert set(r[2] for r in rows) == tests and len(rows) == len(tests)
    assert sorted(int(r[0]) for r in rows) == list(range(1, len(tests)+1))
    assert {int(r[1]) for r in rows} == {len(tests)}
    assert "100% tests passed" in contents
    for test in ("hbf_ocp_block_replay","hbf_ocp_coalesced_health","hbf_retired_refresh_epoch","hbf_ocp_capacity"):
        assert test in tests
    saved = f"ctest-{name}.txt.gz"
    (HERE / saved).write_bytes(gzip.compress(source, mtime=0))
    report = dict(build=build,device_index=index,passed=len(rows),log=saved,
                  original_log_sha256=digest(source),binary_sha256=digest((directory/"rolling_page_server").read_bytes()),
                  real_seconds=float(re.search(r"Total Test time \(real\)\s*=\s*([\d.]+) sec",contents)[1]))
    return report, tests


if __name__ == "__main__":
    reports, sets = {}, {}
    for label, args in CASES.items():
        reports[label], sets[label] = collect(label, *args)
    assert sets["debug"] == sets["on"] and sets["off"] < sets["on"]
    paths = ["CMakeLists.txt","src/rolling_page_server.cpp","src/hbf_thermal_feedback.hpp",
             "src/hbf_thermal_admission.hpp","src/online_hbm.hpp","tests/hbf_ocp_block_replay.py",
             "tests/hbf_ocp_coalesced_health.py","tests/hbf_retired_refresh_epoch.py","scripts/prepare_eventlab.py"]
    result = dict(ctest=subprocess.check_output([CTEST, "--version"],text=True).splitlines()[0],
                  configurations=reports, only_with_device_index=sorted(sets["on"]-sets["off"]),
                  source_sha256={path:digest((ROOT/path).read_bytes()) for path in paths})
    (HERE/"regression.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(reports,indent=2))

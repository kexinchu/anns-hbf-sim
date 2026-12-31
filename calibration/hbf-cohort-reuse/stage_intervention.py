"""Temporary server instrumented to vary only HBM stack count under an identical read schedule."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from service_bounds import PAGE, PAGES, measure

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def replace_once(source, old, new):
    assert source.count(old) == 1, old
    return source.replace(old, new)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compile_instrumented(root, build):
    baseline = gzip.decompress((HERE / "temporary-base.cpp.gz").read_bytes())
    source = replace_once(
        baseline.decode(),
        "    mem.capacity_bytes = 1 << 20;",
        """    mem.capacity_bytes = 1 << 20;
    const char* audit_setting = std::getenv("ANNS_AUDIT_HBM_STACKS");
    require(audit_setting, "stage intervention requires a stack count");
    mem.stacks = strict_decimal(audit_setting, 2);
    require(mem.stacks > 0, "stage intervention requires one or two stacks");
    std::map<U, std::pair<U,U>> audit_bursts;""",
    )
    source = replace_once(
        source,
        "}, [](U, U, U, U) {});",
        """}, [&](U lane, U start, U end, U bytes) {
        require(end > start && bytes == 32, "unexpected staged HBM burst");
        auto& record = audit_bursts[lane];
        ++record.first;
        record.second += end-start;
    });""",
    )
    source = replace_once(
        source,
        "    return 0;\n} catch",
        """    for (const auto& [key, stats] : audit_bursts)
        std::cout << "AUDIT-HBM " << key << ' ' << stats.first << ' ' << stats.second << '\\n';
    return 0;
} catch""",
    )
    path = root / "instrumented.cpp"
    path.write_text(source)
    binary = root / "rolling_page_server"
    libs = [build / "eventlab/libhbf_eventlab.a", build / "libanns_hbm.a"]
    compiler = "c++"
    subprocess.run(
        [
            compiler,
            "-std=gnu++20",
            "-O3",
            "-DNDEBUG",
            "-I",
            str(REPO / "src"),
            "-I",
            str(build / "eventlab-overlay/include"),
            "-I",
            str(REPO / "vendor/HBXim/src"),
            path,
            *libs,
            "-o",
            binary,
        ],
        check=True,
    )
    return binary, dict(
        source=hashlib.sha256(baseline).hexdigest(),
        variant_source=sha(path),
        binary=sha(binary),
        online_hbm=sha(REPO / "src/online_hbm.hpp"),
        compiler=subprocess.check_output([compiler, "-dumpfullversion"], text=True).strip(),
        libraries={lib.name: sha(lib) for lib in libs},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--build", type=Path, default=REPO / "build/hbf-ftl-audit/read-error-build")
    args = parser.parse_args()
    ref = json.loads((HERE / "service-bounds.json").read_text())
    rows = []
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        binary, hashes = compile_instrumented(root, args.build.resolve())
        data = b"".join(hashlib.shake_256(f"bw-{p}".encode()).digest(PAGE) for p in range(PAGES))
        (root / "data").write_bytes(data)
        assert sha(root / "data") == ref["payload_sha256"]
        (root / "pages").write_text("".join(f"{p}\n" for p in range(PAGES)))
        for channels, frames in [(1, 64), (2, 64), (16, 128)]:
            original = next(
                row
                for row in ref["rows"]
                if (row["channels"], row["frames"], row["grade"]) == (channels, frames, 3)
            )
            for stacks in [1, 2]:
                result = measure(root, binary, channels, frames, 3, data, audit_stacks=stacks)
                if stacks == 1:
                    # Audit callback, isolated compilation and inactive later
                    # features must leave every archived measurement unchanged.
                    assert all(result[key] == value for key, value in original.items())
                print(channels, frames, stacks, result["observed_payload_GBps"], flush=True)
                rows.append(result)
    args.out.write_text(
        json.dumps(
            dict(
                hashes=hashes,
                payload_sha256=ref["payload_sha256"],
                compared_to=ref["binary_sha256"],
                rows=rows,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()

"""Compare old and final pinned Release on identical prefixes through actual migrations."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUILD = ROOT / "build/hbf-ftl-audit"
OLD = "f0146013d1106bddcbbc51ee9d1c0b2df721688d8c51621cf5d00cfd6dad421d"
RELEASE = "be03529181fca4778ea147a24798ca031fad12642e846847c2929d36241d9b29"
PROGRAMS = {"matrix":(BUILD/"rolling_page_server-staging-f0146013",OLD),
            "release":(BUILD/"rolling_page_server-release-be035291",RELEASE)}
PREFIX = {"ivf":99,"graph":28}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def execute(task):
    version,mode,scratch = task
    binary,expected = PROGRAMS[version]
    assert sha(binary) == expected
    subprocess.run([sys.executable,str(HERE/"replay.py"),mode,"--stacks","1","--threshold","336",
                    "--queries",str(PREFIX[mode]),"--server",str(binary),"--expect-server-sha256",expected,
                    "--out",str(scratch/version)],env=dict(os.environ,OPENBLAS_NUM_THREADS="1"),check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch",type=Path,default=BUILD/"sift-service-distribution-audit/release-prefix")
    parser.add_argument("--verify-only",action="store_true")
    args = parser.parse_args()
    independent = json.loads((HERE/"independent.json").read_text())
    assert independent["complete"] and independent["checked_run_count"] == 12
    if not args.verify_only:
        tasks = [(v,m,args.scratch) for v in PROGRAMS for m in PREFIX]
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(execute,tasks))
    cases = {}
    for mode,n in PREFIX.items():
        name = f"{mode}-forward-s1-x336.json"
        matrix_path = HERE/name
        assert sha(matrix_path) == independent["per_run"][matrix_path.stem]["run_sha256"]
        matrix = json.loads(matrix_path.read_text())
        runs = {}
        for version,(binary,h) in PROGRAMS.items():
            path = args.scratch/version/name
            run = json.loads(path.read_text())
            assert sha(binary) == h == run["server_sha256"]
            assert run["queries"] == matrix["queries"][:n]
            assert run["ftl"]["refreshes"] > 0 and run["ftl"]["copy_reads"] == run["ftl"]["programs"] > 0
            assert any(r["commits"]>0 for r in run["queries"])
            runs[version] = run
        old,current = runs.values()
        old_fields = {k:v for k,v in old.items() if k!="server_sha256"}
        current_fields = {k:v for k,v in current.items() if k!="server_sha256"}
        assert old_fields == current_fields, sorted(k for k in set(old_fields)|set(current_fields)
                                                    if old_fields.get(k)!=current_fields.get(k))
        rows = current["queries"]
        cases[mode] = dict(queries=n, query_ids=[r["qid"] for r in rows],
            compared_fields="Every JSON value except server binary SHA-256. Actual query rows also equal the original persistent 128-query arm prefix, for which independent source-derived ordered frontiers, returned-page SHA and answers passed.",
            independent_frontiers=sum(len(r["frontier"]) for r in rows),
            returned_pages=sum(r["pages"] for r in rows), official_top10_hits=sum(r["official_hits"] for r in rows),
            query_end_ps=current["query_end_ps"], drained_ps=current["drained_ps"], ftl=current["ftl"],
            physical=current["physical"], hbm_bursts=current["hbm_bursts"],
            migration_hbm_bursts=current["hbm_stage"]["migration_bursts"],
            active_query_rows=[{k:r[k] for k in ("qid","pages","duration_ps","inflight_begin","inflight_end",
                                                 "commits","migration_programs")}
                               for r in rows if r["commits"] or r["migration_programs"] or r["inflight_begin"] or r["inflight_end"]],
            checksums={v:sha(args.scratch/v/name) for v in PROGRAMS},
            original_matrix_arm_sha256=sha(matrix_path))
    out=dict(old_build_sha256=OLD,final_release_sha256=RELEASE,tests=cases,
        design="Identical initial full SIFT images, seeded forward order, strict X=336, 64 frames, grade 3, one HBM stack. Select the original predefined-query prefixes to include the pinned matrix's first migration (and a second graph active query). Each binary actually runs a fresh persistent native process per method and drains after the prefix. Prefixes were chosen using known completed migrations and do not estimate frequency.",
        scope="Release comparison covers only these X=336 one-HBM-stack forward prefixes in the original order. The remaining 12-arm measurements retain their distinct pinned binary. No source, timing, hardware validation or equivalence for other features follows from these traces.")
    (HERE/"release-prefix.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__ == "__main__":
    main()

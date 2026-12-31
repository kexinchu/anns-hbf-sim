"""Review micro archives and the two published SK sensitivity examples."""
from pathlib import Path
import argparse
import json
import subprocess
from boundary_review import audit
from ledger_review import ROOT, read, sha, verified


def check_archive(micro, matrix):
    m = read(micro / "run.json")
    basis = read(matrix / "run.json")
    assert m["experiment_id"] == basis["experiment_id"] == "E061"
    assert m["status"] == "completed" and m["exit_code"] == 0 and m["started_at"] < m["finished_at"]
    files = {str(f.relative_to(ROOT)) for f in (micro / "raw").rglob("*") if f.is_file()}
    assert files == set(m["raw_sha256"]) == set(m["raw_paths"])
    for f, digest in m["raw_sha256"].items():
        verified(ROOT / f, digest)
    sources = m["source_versions"]
    assert sources["pins"] == basis["source_versions"]["pins"]
    assert sources["pins"]["MQSim"]["commit"] == "51f0f2d3fed92d88ef4a0fa61a38024b07bf9d16"
    for f, digest in sources["sha256"].items():
        verified(micro / "raw/source" / f, digest)
        if f in basis["source_versions"]["sha256"] and f != "CMakeLists.txt":
            verified(matrix / "raw/source" / f, digest)
    exe = matrix / "raw/anns_sg3_replay"
    verified(micro / "raw/anns_sg3_replay", sha(exe))
    symbols = {}
    for binary,names in {
        "anns_sg3_replay": ["mqsim_nand::sense_ps", "mqsim_nand::select",
                            "SSD_Components::TSU_Base::issue_command_to_chip"],
        "mqsim_nand_probe": ["MQSimEngine::Engine::Start_simulation",
                             "NVM::FlashMemory::Flash_Chip::Execute_simulator_event",
                             "NVM::FlashMemory::Flash_Chip::start_command_execution"],
    }.items():
        listing = subprocess.check_output(["nm","-C",micro / "raw" / binary], text=True)
        assert all(f" T {symbol}(" in listing for symbol in names)
        symbols[binary] = names
    return dict(manifest_sha256=sha(micro / "run.json"), files=len(files),
                replay_sha256=sha(exe), symbols=symbols)


def sk_case(directory, exe_sha):
    rows, _ = audit(directory / "four", [0,16,256,2048], 8, 2, "independent")
    reuse, _ = audit(directory / "reuse", [0,0,1,0], 8, 2, "independent")
    a,b,c,d = rows
    assert [r["accepted"]-a["accepted"] for r in rows] == [0,63,126,189]
    assert [r["kind"] for r in reuse] == ["miss", "join", "miss", "hit"]
    assert b["core_start"] == b["media"] and c["core_start"] == a["core_end"]
    assert d["sense"] == a["media"] and d["sense"] < a["finish"]
    result = dict(binary_sha256=exe_sha, cold_ps=a["done"]-a["offer"],
                  other_die_return_from_decode_ps=b["done"]-b["decode"],
                  other_plane_core_wait_ps=c["core_start"]-c["media"],
                  same_plane_second_from_first_offer_ps=d["done"]-a["offer"],
                  same_plane_second_from_own_offer_ps=d["done"]-d["offer"],
                  hit_ps=reuse[-1]["done"]-reuse[-1]["offer"])
    assert result == read(directory / "checks.json")
    return result


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("micro", type=Path)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("sk", type=Path)
    args = parser.parse_args()
    out = check_archive(args.micro.resolve(), args.matrix.resolve())
    out["sk"] = sk_case(args.sk, out["replay_sha256"])
    print(json.dumps(out, indent=2))

"""Verify the one-node HBF package at 24 hours using archived LAION IVF and graph queries."""
import argparse
import json
import math
from pathlib import Path

from hbf_ftl_anns_closure import Media
from hbf_ftl_laion_closure import (
    LaionArchive, QUERY_ORDER, closure_image, file_hash, hash_bytes, read_thermal_layers,
)


DAY_PS = 86_400 * 10**12
SAMPLE_PS = 100_000_000_000
NAND_TIMING_PS = (4_000_000, 75_000_000, 2_000_000_000)
ACTIVATION_MEV = 1040
READ_ENERGY_PJ = 8 * 4096 * 8
CAPACITY_J_K = 0.3
RESISTANCE_K_W = 2
AMBIENT_C = 45
STATIC_W = 2
STEADY_C = AMBIENT_C + RESISTANCE_K_W * STATIC_W
FLASH_DOCS = "https://github.com/FlashLabAE/HBFSim/blob/8ab183cc511770649c084eb58b048aabfc60afbc/docs/reference/"


def write_profile(path):
    # A one-node stack uses only its sink conductance. All NAND lanes heat the same node.
    path.write_text(
        f"layers 1\nambient_mC {AMBIENT_C * 1000}\ncapacity_nJ_per_K {round(CAPACITY_J_K * 1e9)}\n"
        f"vertical_uW_per_K 500000\nsink_uW_per_K {round(1e6 / RESISTANCE_K_W)}\n"
        f"sample_ps {SAMPLE_PS}\nsense_pJ {READ_ENERGY_PJ}\nprogram_pJ 4915200\nerase_pJ 131000000\n"
        f"lane_layers 0 0 0 0\nlayer_power_uW {STATIC_W * 1_000_000}\n"
    )


def package_state(media):
    node, = read_thermal_layers(media, SAMPLE_PS, layers_count=1)
    return dict(sample_ps=node["sample_ps"], temperature_c=node["temp_mc"] / 1000,
                senses=node["senses"], programs=node["programs"], erases=node["erases"])


def run_arm(archive, arm, server, out, profile):
    out.mkdir()
    refs = archive.reference_queries(arm)
    visited = set.union(*(ref[2] for ref in refs))
    layout, image, payload, digests = closure_image(out, archive.base, visited)
    with Media(str(server), image, payload, 0, pool=3, retention=(DAY_PS, 85_000, ACTIVATION_MEV),
               thermal_profile=profile, nand_timing_ps=NAND_TIMING_PS) as media:
        media.command(f"WAIT {DAY_PS - 1}")
        start = package_state(media)
        assert media.now == start["sample_ps"] == DAY_PS
        assert abs(start["temperature_c"] - STEADY_C) < 1e-8
        assert not any(start[k] for k in ("senses", "erases", "programs"))
        answers = archive.replay(arm, media, layout, digests, refs)
        finish = media.now
        media.command("DRAIN")
        migration = media.counts()
        assert not any(migration.values())

        # At equilibrium the transient at the next sample is a sum of decaying read pulses.
        # Placing every pulse at the first or last query time bounds that sum independently.
        sample_at = (media.now // SAMPLE_PS + 1) * SAMPLE_PS
        media.command(f"WAIT {sample_at - media.now - 1}")
        end = package_state(media)
        assert end["sample_ps"] == sample_at and end["senses"] == media.senses
        assert end["programs"] == 0 and end["erases"] == 0
        retention = media.retention_counts()
        assert not any(retention.values())
        deposited_j = end["senses"] * (READ_ENERGY_PJ * 1e-12)
        tau_s = RESISTANCE_K_W * CAPACITY_J_K
        temp_bounds = [STEADY_C + deposited_j / CAPACITY_J_K * math.exp(-(sample_at - t) * 1e-12 / tau_s)
                       for t in (DAY_PS, finish)]
        assert temp_bounds[0] - 1e-9 <= end["temperature_c"] <= temp_bounds[1] + 1e-9
        media.send("HBM-EPOCHS")
        assert media.receive() == ["HBM-EPOCHS", "1"]
        return dict(**answers, workload_duration_ps=finish - DAY_PS, at_query_start=start,
                    at_next_thermal_sample=end, expected_sample_temp_c_bounds=temp_bounds,
                    thermal_sense_heat_j=deposited_j, demand_pages=media.requests, digest_checked=media.requests,
                    retention=retention, migration=migration, hbm_rebases=1, payload_sha256=file_hash(payload))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path, help="new output directory")
    args = parser.parse_args()
    server = args.server.resolve()
    digest = file_hash(server)
    archive = LaionArchive.load(args.archive)
    args.out.mkdir()
    profile = args.out / "package.thermal"
    write_profile(profile)
    workloads = {}
    for arm in ("ivf", "graph"):
        workloads[arm] = run_arm(archive, arm, server, args.out / arm, profile)
        print(arm, workloads[arm]["response_ps"], workloads[arm]["at_next_thermal_sample"], flush=True)
    assert file_hash(server) == digest
    sources = {
        "power_energy_rc": FLASH_DOCS + "thermal-parameters.md", "media_timing": FLASH_DOCS + "model.md",
        "24h_power_on_at_85C": "https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=106",
        "activation_energy_1_04eV": "https://arxiv.org/html/2609.09800#S8",
    }
    report = dict(binary_sha256=digest, sources=sources,
                  topology="4 lanes collapsed to one isothermal package node, no interlayer gradient",
                  profile_sha256=file_hash(profile), nand_timing_ps=NAND_TIMING_PS, ambient_c=AMBIENT_C,
                  background_w=STATIC_W, c_j_k=CAPACITY_J_K, r_k_w=RESISTANCE_K_W, nominal_lifetime_ps=DAY_PS,
                  reference_c=85, activation_mev=ACTIVATION_MEV, sample_ps=SAMPLE_PS, temperature_steady_c=STEADY_C,
                  query_ids=QUERY_ORDER, queries_sha256=hash_bytes(archive.queries), candidates_sha256=hash_bytes(archive.candidates),
                  gpu_execution=False, clock="simulated HBF + HBM only", workloads=workloads)
    (args.out / "verdict.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

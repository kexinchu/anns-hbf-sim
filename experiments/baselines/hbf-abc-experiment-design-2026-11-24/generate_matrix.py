"""Generate a design manifest, not a runnable simulator configuration."""
import itertools
import json
from pathlib import Path

CELLS = ["A-IVF", "A-GRAPH", "B-IVF", "B-GRAPH", "C-IVF", "C-GRAPH"]
rows = []
for cell, budget, ready, model in itertools.product(
    CELLS, [1, 2, 8], [1, 32, 256], ["L3", "P3"]
):
    rows.append({
        "id": f"{cell}-hbm{budget}GiB-ready{ready}-{model}",
        "cell": cell,
        "logical_hbm_bytes": budget * 1024**3,
        "ready_query_limit": ready,
        "model": model,
        "status": "planned",
    })

manifest = {
    "kind": "experimental_design_manifest",
    "run_enabled": False,
    "performance_ready": False,
    "hardware_calibrated": False,
    "dataset": {
        "name": "LAION10M",
        "n": 10004480,
        "dimensions": 512,
        "dtype": "float32",
        "metric": "squared_l2",
        "input_hashes": None,
        "tune_query_slice": [0, 512],
        "proposed_eval_query_slice": [4608, 8704],
        "eval_history_audited": False,
        "recall_at_10_floor": 0.96,
        "hbf_storage_budget_bytes": 2 * 10004480 * 512 * 4,
    },
    "compute_measurement": {
        "initial_device": "A6000",
        "memory_type": "GDDR6, not HBM",
        "target_hbm_device_calibrated": False,
        "cost_measurements": None,
        "default_compute_streams": 1,
    },
    "models": {
        "L3": {
            "link_bytes_per_second": 3_000_000_000_000,
            "media_constraints": "relaxed",
            "retain_dependencies_gpu_cost_and_receiver_limits": True,
        },
        "P3": {
            "link_bytes_per_second": 3_000_000_000_000,
            "banks": 1024,
            "topology_channels_dies_banks": [16, 4, 16],
            "activation_page_bytes": 4096,
            "request_granule_bytes": 64,
            "buffers_per_bank": 2,
            "sense_seconds": 3e-6,
            "aggregate_core_bytes_per_second": 3_000_000_000_000,
            "core_mapping": "pending adapter verification",
            "replacement_policy": "fifo",
            "sense_core_overlap": False,
            "staging_bytes_charged_to_hbm": 64 * 1024**2,
            "functional_host_pinned_limit_bytes": 1024**3,
            "cold_supply_upper_bytes_per_second": min(
                3_000_000_000_000, 1024 * 4096 / 3e-6
            ),
            "parameter_status": "declared hypotheses, not hardware calibration",
        },
    },
    "primary_conditions": rows,
    "cache_strata": ["train_warm", "cold"],
    "timing_repeats_per_stratum": 3,
    "primary_condition_count": len(rows),
    "minimum_primary_measurement_count_before_baselines": len(rows) * 2 * 3,
    "run_order": {
        "block_by": ["dataset", "logical_hbm_bytes", "ready_query_limit", "model", "cache_stratum", "repeat"],
        "randomize_within_block": True,
        "seed": 20261124,
    },
    "additional_controls": [
        "C-IVF fixed-probe batching with immediate-known-address submission control",
        "A-IVF direct raw region scan",
        "A-GRAPH centroid router on the identical regions",
        "native tuned algorithms and strongest compatible host optimizations",
        "full-page drain plus equal-budget GPU cache versus selective 64B reads",
    ],
    "secondary_studies": {
        "dataset": "Text2Image10M, native inner product; hashes required",
        "link_only_counterfactual_bytes_per_second": [30_000_000_000, 300_000_000_000, 3_000_000_000_000],
        "link_only_scope": "representative jointly feasible points across all six cells; not SSD measurements",
        "sense_seconds": [10e-6, 20e-6],
        "sense_sweep_ready_limits": [1, 256],
        "sense_sweep_scope": "all six cells and all three budgets",
        "crossovers_and_worst_cases": {
            "resource_expansion_banks": 4096,
            "core_bytes_per_second": 6_000_000_000_000,
            "sense_core_overlap": True,
            "replacement_policy": "lru",
        },
        "additional_recall_floors": [0.90, 0.99],
        "online_arrivals": "same frozen arrival trace across feasible methods",
    },
    "prerequisites": [
        "model analytic checks and unconstrained-address supply sweep",
        "six real search implementations and native compatible baselines",
        "input/index/source hashes and evaluation-history audit",
        "quality tuning on tune queries only",
        "independent memory, storage and causal visibility accounting",
        "real GPU phase costs and declared target receiver model",
    ],
}

assert len(rows) == 108
assert len({r["id"] for r in rows}) == 108
assert manifest["minimum_primary_measurement_count_before_baselines"] == 648
assert all(r["status"] == "planned" for r in rows)
path = Path(__file__).with_name("matrix.json")
path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
print(f"Wrote {path.name}: 108 planned conditions; 648 cache/repeat runs before baselines.")

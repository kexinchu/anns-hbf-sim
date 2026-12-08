"""Recompute the reported numbers from archived measurement artifacts (stdlib only)."""
import csv
import json
import statistics as st
from pathlib import Path

P = Path(__file__).resolve().parent
E = P / "evidence"

def summarize(file):
    d = json.loads((E / file).read_text())
    rows = d["rows"] if isinstance(d, dict) else d
    rows = [r for r in rows if r["rep"] > 0]
    scale = 2048 / rows[0]["batch"]
    keys = [k for k, v in rows[0].items() if isinstance(v, (int, float)) and (k.endswith("_ms") or k.endswith("_bytes"))]
    result = {k: st.mean(r[k] for r in rows) * scale for k in keys}
    result["stages_ms"] = {k: st.mean(r["stages_ms"][k] for r in rows) * scale for k in rows[0]["stages_ms"]}
    result["rep_wall_ms"] = {rep: st.mean(r["wall_ms"] for r in rows if r["rep"] == rep) * scale for rep in (1, 2, 3)}
    result["peak_live_bytes"] = max(r["peak_live"] for r in rows)
    result["quality"] = {k: d[k] for k in ("recall", "good_fraction")} if isinstance(d, dict) else json.loads((E / "raw_quality.json").read_text())
    if "logical_traffic" in rows[0]:
        result["logical_traffic"] = {k: st.mean(r["logical_traffic"][k] for r in rows) * scale for k in rows[0]["logical_traffic"]}
    else:
        # useful_flops is summed over every selected list, unlike last-group-only diagnostics.
        result["logical_score_write_bytes"] = st.mean(r["useful_flops"] for r in rows) / (2 * 200) * 4
    return result

out = {
    "native": json.loads((E / "quant_summary.json").read_text()),
    "raw": summarize("raw_half_B2048_results.json"),
    "decoded": summarize("b6_B2048_g128_p512_cfg1_fold_stream_plan_results.json"),
    "decoded_compact": summarize("b6_B2048_g128_p512_cfg1_fold_stream_plan_compact_results.json"),
    "decoded_resident": summarize("b6_B256_g32_p512_cfg1_fold_resident_plan_results.json"),
}
out["trace_kernel_ms"] = {}
for name in ("raw", "decoded", "compact", "quant"):
    rows = list(csv.DictReader((E / f"{name}_stats_cuda_gpu_kern_sum.csv").open()))
    out["trace_kernel_ms"][name] = sum(float(r["Total Time (ns)"]) for r in rows) / 1e6
out["conditional_raw_ms"] = {b: out["raw"]["compute_endpoint_ms"] + 4000 / b for b in (25, 50, 100, 200, 1000, 3000)}
out["conditional_crossing_vs_free_decoded_GBs"] = 4000 / (out["trace_kernel_ms"]["compact"] - out["raw"]["compute_endpoint_ms"])
out["guard_status"] = {}
for name in ("quant_formal", "raw_half_formal", "decoded_fold_formal", "resident_B256_g32", "decoded_compact", "trace_decoded", "trace_raw", "trace_quant", "trace_compact"):
    d = json.loads((E / f"{name}_guard.json").read_text())
    assert not d["invalid"] and d["returncode"] == 0, name
    out["guard_status"][name] = {k: d[k] for k in ("gpu", "uuid", "start", "end", "invalid", "returncode")}
(P / "summary.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))

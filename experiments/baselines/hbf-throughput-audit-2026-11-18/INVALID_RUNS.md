# Discarded diagnostics

These attempts are excluded from every valid sensitivity summary.

1. Initial smoke invocation stopped at a Python unmatched-parenthesis syntax error before any replay. The source was corrected. This early log was overwritten; the tool-call transcript retains the error.
2. The next smoke incorrectly selected a frozen policy by exact dictionary equality, missing its extra `label` field. A worker's `StopIteration` ended iteration and printed `COMPLETE 0`. No case completed. The selector now asserts one subset-key match and completion requires exactly the planned case count. This early log was overwritten; the transcript retains it.
3. A subsequent baseline/strict smoke passed, but independent review identified that the planned `gpu_half` branch addressed a profile field the engine does not consume. The in-progress formal run was explicitly terminated. Its source, protocol, partial summary and log are preserved remotely under `invalid_v1/`; they are not valid repeats. The modified branch now halves `services[*].duration_us_by_batch`, the field used by GPU dispatch. The old partial run ended before providing a valid complete study.
4. The strict candidate selector was rewritten to filter blocked misses before priority selection, preserving legal hits. An independent invariant now checks senses against all same-bank transfers, including cache-hit transfers. Whole-run count scope and measurement-window busy scope are explicitly separated.

Valid work begins with the revised three-case smoke (baseline, strict, gpu_half), followed by all nine variants at two paired arrival seeds. The final protocol/source hashes, per-case hashes, result count and invariants must all pass before reporting results. The ordinary policy is frozen; no confirmation-query tuning occurred. These diagnostics do not estimate maximum sustainable QPS or compare retuned best policies.

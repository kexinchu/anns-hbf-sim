# Opt-in all-bank refresh through CPU ANNS online HBM

Baseline 6683d20. `ANNS_HBM_REFRESH=all-bank` now enables HBXim's existing all-bank refresh model in the real `anns_loop_concurrent` path. Unset or `off` preserves default behavior; unknown values reject. The synthetic `anns_loop_bank` rejects `all-bank` explicitly. Refresh-enabled successful runs emit the actual backend refresh count and uncalibrated flags. No timing parameters were fitted or changed: pinned vendor defaults tREFI=3900ns, tRFC=350ns, 0.625ns command clock.

Three actual refresh-off/on pairs: default fixture, one frame with a 4us producer delay, and wire_writeback. Each succeeds, drains host/device/HBM resources, preserves exact top-k/recall records, final byte and buffer accounting, and passes `verify.validate`'s independent causality/resource/lifecycle checks. Each refresh-on run reports nonzero refresh count; verdict.json records counts. Unknown mode and unsupported synthetic bank backend are rejected with no PASS output. Raw traces, stderr, executable/source hashes are retained. This is the existing 256-vector CPU toy IVF fixture, not billion-scale ANN, GPU timing, or independent physical refresh scheduling.

The donor test adds six open-row scenarios: previous read/write at 0/3850/3890ns, then same-row read at 3900ns. Independent expected completion:

```
column = first + rounded(tRCDRD or tRCDWR)
end = column + rounded(CL or CWL) + rounded(burst)
PRE gate = max(first+rounded(tRAS), write ? end+rounded(tWR) : column+rounded(tRTP))
finish = max(3900, PRE gate) + rounded(tRP) + rounded(tRFC) + cold_read
```

Each exactly matches actual HBXim execution and refresh count=1. All differ from the inappropriate closed-bank formula, protecting against silently omitting precharge. The near-deadline write case specifically exercises tWR postponement. Together with six previous closed-bank cases and two configuration negatives, these are boundary tests, not a complete JEDEC timing proof. Open-row checks use direct donor execution; the ANNS runs separately exercise the online path.

Three CTests pass locally: anns_bank, hbm_refresh_contract, anns_refresh_contract. The new ANNS test is included by the normal full CTest CI invocation; this archive does not claim completed CI or a new full sanitizer ANNS run.

HBXim resolves due refresh lazily before the first command of an access; requests can span a nominal deadline and refresh can be postponed. Autonomous idle refresh, same-bank refresh, all inter-PC races, actual GPU/HBM calibration, and matching HAVEN's HBM2E parameters remain open. No hardware/paper-curve gate is closed. No fit data used; performance_ready=false.

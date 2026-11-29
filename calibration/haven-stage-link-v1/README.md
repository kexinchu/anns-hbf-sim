# packed-v1 stage-link correctness evidence

CPU-only, explicit logical encoding and shared half-duplex service assumption; not HAVEN or OCP hardware calibration. See ../../docs/HAVEN_STAGE_LINK_ZH.md.

18 real DeviceDriver/online pipeline runs (3 layouts x batch/bounded streaming x 1/47/1000000 decimal GB/s) pass independent rational service-time and queue accounting and preserve old-model top-k. 87 negative checks reject wrong times, idle bubbles, units/encoding and invalid options. Two compiled producer mutations (omit result ID, floor time) complete normally and are rejected. Mutant source/output/status retained; binaries excluded.

12 legacy default cases preserve complete stdout AND diagnostic stderr against before binary. HAVEN CTest regression: 19/19; strengthened final link contract separately rerun and passes. This does not rerun the 24704-parent random-window experiment, change service-v2/payload-v3, infer physical link sharing, or independently predict media completion. No fit, paper reproduction, hardware calibration, or performance gate enabled.

Replay: python3 tests/haven_stage_link_contract.py BUILD/haven_online_probe OUTPUT; python3 tests/haven_stage_link_mutations.py BUILD OUTPUT. Run from repository root. Candidate input is input.txt; mutant input is two rows 0 1 2 and 4 5 6. Every positive run uses slots=2, page_qd=4. Query encoding is f64 even for u8 database layouts. Test bandwidths are synthetic correctness probes, not fitted/validation paper data.

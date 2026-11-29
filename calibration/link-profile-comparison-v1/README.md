# Executed source-profile comparison (not calibration)

Baseline local commit: `1f39928b117f3a60d06784cf42f07a89df5aa9a9`.
Upstream HBFSim pinned to `8ab183cc511770649c084eb58b048aabfc60afbc`.
The runner compiles the **actual donor header and actual generated EventLab profile implementation**, not transcribed profile functions. `source_sha256` records exact inputs. Upstream code is not vendored here; `probe.cpp` is our harness.

Primary source: [HBFSim speed_grade](https://github.com/FlashLabAE/HBFSim/blob/8ab183cc511770649c084eb58b048aabfc60afbc/src/physical/hbf/hbf_standard.hpp), [OCP HBF 0.7 PDF](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/).

| Grade | EventLab section-based GB/s/channel | HBFSim Table-based GB/s/channel | 64 B analytical service ps, local / donor |
|---|---:|---:|---:|
| 1 | 48 | 48 | 1334 / 1334 |
| 2 | 94 | 96 | 681 / 667 |
| 3 | 188 | 192 | 341 / 334 |

SG2 maximum aggregate effective payload ceilings are 1504 vs 1536 decimal GB/s; SG3 3008 vs 3072. Donor/local rate ratio is 48/47, while the local deficit relative to donor is 1/48 (2.0833%). Integer rounding changes individual transfer-time ratios. These are source-choice and arithmetic differences, not measured hardware error.

The runner executes three valid grade pairs and six invalid-grade checks (0,4,UINT_MAX on each implementation). Independent Fraction bounds check nine payload/grade pairs (64,256,4096 B); eighteen profile/coverage corruptions are rejected. Analytical service time is ceil(bytes*1000/rate) ps, explicitly **not** execution of either scheduler. A 4096 B analytical transfer must not be confused with 64 separately rounded 64 B responses. Existing `link_accounting_contract` checks actual DeviceDriver serialization separately.

This comparison does not resolve the specification discrepancy: Tables 2/4 use the 75% efficiency-derived 48/96/192; sections 5.1.2.2–3 use 94/188. No erratum is established by this audit. Do not charge the same efficiency twice or change frozen service-v2/payload-v3 profiles to match another simulator.

HBFSim defaults also differ in topology, media timing, command size and burst arrival protocol. Its agreement with the table is not independent hardware calibration. No curve fitting was performed; fit set remains empty. All three readiness gates remain false.

Reproduce: obtain the pinned `src/physical/hbf/hbf_standard.hpp` above; runner verifies SHA256 before compiling:

```
python3 scripts/compare_link_profiles.py /path/hbf_standard.hpp /path/build/eventlab-overlay /tmp/new-profile-evidence
python3 tests/link_profile_comparison_contract.py
```

Output directory must be new; no prior evidence is overwritten. `ctest.txt` records the local regression scope, including historical full long-stream CHECK/indexed audit (not a fresh rerun of all long simulations).

Local regression: 5/5 CTests passed. Initial run missed the unbuilt link_accounting_probe; that failure log is retained, then the target was built and the same scope rerun. No production simulation semantics changed.

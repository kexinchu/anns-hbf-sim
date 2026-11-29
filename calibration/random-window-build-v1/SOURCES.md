# Bandwidth evidence rechecked 2026-11-29

OCP HBF v0.7.0, printed p16 Table 2: 4096 GB/s raw, 75% AXI efficiency,
3072 GB/s effective. Printed p32, §5.1.2.2: SG2 module raw 128 GB/s,
system 94 GB/s, at most 16 modules. Table 4 instead gives 1.536 TB/s.
Thus 94*16=1504 versus 1536 decimal GB/s is still an unresolved 2.08333%
difference. No extra response charge is inferred and no fitted correction applied.
Source: https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/

RETRIEVE IV.C/Table II, printed p4: 16 channels, 4 dies/channel, 16 banks/die;
page buffers 2/bank, page size 4KiB; 1.536 TB/s SG2. Nominal sense is fitted
to fully utilized bank throughput, not independently measured (prose 2.7us,
table 2.72us; Fig7 label 2.73us). Do not silently change the frozen 2.72us.
Host-requested bytes and activated-page bytes are tracked separately.
Source: https://research.ece.cornell.edu/retrieve/camera-ready/retrieve26-final50.pdf

Conditional model arithmetic, NOT measurements or calibration:

- GB/s = requested payload bytes * 1000 / simulated picoseconds.
- With 1024 continuously sensing banks, 4KiB per sense and 2.72us sense,
  sense-only page service capacity = 1024*4096/2.72us = 1542.023529 GB/s.
- With at most 128 outstanding one-page parents, ALL MISSES and no shared
  activation/cache hits, at most 128 banks can be sensing for those parents:
  sense-only capacity = 192.752941 GB/s for 4096B, 12.047059 GB/s for 256B.
- These are conditional upper bounds before transfer costs. Cache hits can
  violate an all-miss bound; it must NOT be installed as a universal assertion.
- The frozen QD128 fixture has around 120 busy banks for 4KiB. Its measured
  *model* useful throughput of about 180–182 GB/s is not a full-utilization
  peak test. Comparison to paper peak 1536 GB/s without matching concurrency
  would confound offered work with model capacity.

The paper's exact Figure3 input/QD/window data remain unavailable. None of this
supplies held-out calibration. Fit set stays empty; validation traces are not fitted.

The existing service-v2 per-64B response charge is 80 service bytes at 94 GB/s;
its continuous-arithmetic aggregate payload limit is 1203.2 GB/s (integer-ps
serialization reduces this further). Payload-v3's 1504 GB/s nominal effective
budget is a separate model interpretation. Both are far above the QD128 all-miss
sense-only limit for this fixture. Similar random-window curves therefore do
not validate either overhead interpretation. Hot, saturated-link checks remain
separate from this window diagnostic; see docs/LINK_BANDWIDTH_AUDIT_ZH.md and
docs/LINK_PAYLOAD_V3_ZH.md. Never fit the random curves by hiding a wire-cost change.

Artifact availability recheck (bounded search, not proof of nonexistence): the
RETRIEVE program at https://research.ece.cornell.edu/retrieve/ links this paper's
PDF but no code/data artifact. PDF text search for `github` returned no match.
Web searches for the exact title plus code/GitHub and GitHub repository searches
for `"HBF" "retrieval"` and `"HBF" "Seoyoung"` did not locate an author artifact.
Consequently no Figure3 source trace, QD specification or numeric curve was newly
verified in this increment. No correspondence was sent and no plot was digitized
and relabeled as an independent raw measurement.

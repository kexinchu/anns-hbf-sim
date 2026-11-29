# Immutable candidate page coverage

The old payload deliver() recalculated pages() for every task on every delivered
page, allocating sets and validating invariant candidate lists repeatedly. The
constructor now owns immutable dimensions, element width and candidate IDs, builds
requested pages once, and delivery checks the per-job sorted set with binary search.
The cache is private; pages() returns a copy. Constructor rejection of unsupported
layouts, duplicate IDs and invalid ranges remains. This changes host execution
work, not simulated cost or physical SRAM capacity. No speedup number is claimed.

The independent C++ oracle enumerates vector bytes to compute required pages,
including cross-page u8/f32 vectors, all 1024 IDs, 32 jobs, and shuffled candidates.
It checks returned-copy isolation and duplicate/unrequested delivery rejection.
The initial negative test used an address beyond the backing store, so removing
the membership check still failed at the range guard: the mutant survived that
initial test. The final test uses sparse jobs and an unrequested page *inside* the
backing store. All three compiled mutants are now rejected: missing final page,
wrong initial page, and disabled requested-page membership. This strengthens the
test rather than claiming the initial coverage was sufficient.

The existing frozen 12 paired pipeline fixtures exercise three layouts, cold and
preread preparation, resident and turnover sets, packed-v1 and both page policies.
Default stdout/stderr match the original archive. Eligible stdout/stderr separately
match the original eligible archive. Independent lifecycle tests reject 27 malformed
cases and six wrong-policy traces. These are 12 paired cases, not the full 24 matrix
nor a fresh full long-window run. Existing immutable long-window evidence is retained.

No changes to OCP service-v2/payload-v3, QD, arrival, simulated timestamps, numeric
precision, sort/MAC assumptions or the steady-window 5% criterion. No fitting.
hardware_calibrated=false, paper_curve_reproduced=false, performance_ready=false.

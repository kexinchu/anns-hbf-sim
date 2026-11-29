# Cache lease ownership checks

Eight declared ownership phases exercise the actual BankCache and move-only
ReadResultLease. Two references to one page must keep its slot protected until
both release; invalidating a tag must not revoke existing result data; the
second bank is independent; stale fill completion must not finish a replacement
fill; premature loads are rejected; all invalidated storage drains to zero.
A Python expected-state table does not import cache implementation code.
43 corrupted numeric observations are rejected. Native and Linux ASan/UBSan
outputs match exactly. Linux uses the previously archived full-library -O1
instrumented build; its flags and hashes are recorded, with the new probe linked
using -O1 -std=c++20 -fsanitize=address,undefined -fno-omit-frame-pointer -g.

Three actual production-source mutants are detected. The early reference-count
fault fails the independent expected-state comparison; pinned replacement and
omitted generation validation instead trigger production invariant guards.
These are explicitly distinguished in the verdict, not all claimed as failures
of an independent timing reference. Initial local build failed because the new
target required CMake regeneration; that log is preserved, subsequent build and
CTest passed.

This is a component ownership contract, NOT a full DeviceDriver egress/reset
race oracle, nor evidence that copying from page buffer to egress is physically
instantaneous. That complete-path timing/competition gap remains open. No
parameter fitting, paper-curve acceptance or ANNS performance run is enabled.

# Real1B ordinary bank fit: resource preflight before launch

Source-only plan. The geometry construction is still live and B has not supplied its final CSR statistics. No fit, allocation rehearsal or rewritten mapper is launched. Preserve the independently reviewed `bank_page_incidence.py` as the primary algorithm; passing its tiny tests under2GiB does not bound a real fit.

## Required statistics from frozen B outputs

For training rows only, bind candidate/order/geometry/file-inventory hashes and obtain:

- Q, total distinct query-page incidences I, touched logical pages P, maximum pages in one row, and per-page query-frequency histogram `H[f]` for1≤f≤Q. Verify `sum H=P` and `sum f*H=I`.
- Maximum page frequency, touched destination counts for each of256 **decoded** banks, per-file touched counts, and the actual full directory domain S. Here the audited S is32,767,939 and the uint32 directory alone is131,071,756B.
- Exact CSR dtypes/bytes and which buffers the outer wrapper retains: namespace keys, serving-order dense pages, sorted fitting dense pages, masks, offsets, IDs, compact-control maps and prior outputs. Fit must not accidentally retain all address variants or evaluation data.
- Available physical memory, cgroup/address-space ceilings, other resident processes, CPython/NumPy versions and the runtime allocation limits. A nominal machine memory number is not a process budget.

B can emit these as descriptive metadata, without invoking greedy placement. A bounded page-frequency count over S slots avoids a Python membership dictionary just to measure the dictionary: use a fixed integer counter array and chunk the CSR. Its memory and hashes must be reported. Distinctness within each CSR row is already a required invariant, so one increment equals one query occurrence.

## Why the current Python representation may be expensive

The current source constructs a dictionary of P Python page IDs to P Python lists of member query IDs; then touched-page sorting, destination lists and frequency-priority sorting. Member query integers are created once per outer query iteration and shared among list entries; it would be incorrect to charge a new28-byte Python integer for every incidence. The pointer slots and list overallocation still scale with I. Page integer keys, dictionaries, list headers, touched/destination pointers and temporary sorting keys scale with P.

Priority sorting materializes `(-frequency,page)` tuples and temporary pointers. Dictionary growth can temporarily coexist with an older hash table. `check_permutation` additionally materializes uint64 conversion/sort/range arrays over all S slots. Do not budget only the final131MB directory or only the CSR. Check the wrapper's final hash/audit phase separately; retaining an extra native map or converting dtype can exceed the fitting peak.

Use an explicit measured-runtime model, not a claimed universal CPython size:

    M_members ≈ dict_capacity_bytes(P)
                + P*(page_integer_bytes + list_header_bytes)
                + sum_f H[f]*pointer_bytes*list_capacity(f)
    M_ordering ≈ touched/destination/sorted pointers
                 + temporary (negative_frequency,page) keys + sort workspace
    M_numpy = resident_input_bytes + 4*S + 8*Q*256
              + largest_local_membership_copy + permutation_audit_temporaries
    M_required = max(build_peak, ordering_peak, greedy_peak, audit_peak)
                 + allocator/library allowance + headroom.

Obtain object-size/capacity constants from the **same remote Python runtime** by an independently authorized bounded metadata/allocation probe, if existing runtime evidence is insufficient. No trained destination need be chosen in that probe. Use H to account for small lists accurately; a million singleton pages have substantial per-page overhead even when I is modest. Report Python heap/RSS differences and do not treat `sys.getsizeof` sums as exact RSS.

Until calibrated, a deliberately conservative screen is `resident_inputs + 480*P + 16*I + numpy_fixed_and_audit + 2GiB`. This is a safety allowance, not a measured law or a promise that a fit below it will succeed. It includes generous per-page interpreter/ordering overhead and incidence-pointer slack. Compare this expression to16GiB and24GiB separately; do not announce that either is sufficient before actual P/I and co-resident input lifetimes are known. If the screen exceeds the budget, inspect source lifetimes/calibrate or decline that representation instead of launching optimistically. A later successful allocation probe can tighten the bound only with archived evidence.

## Work budget, not just memory

There are P page-placement decisions and O(I) query memberships. For each decision the current source copies `load[member_queries]`, an f×256 int64 array, then performs max and sum and updates the member rows. The local-copy payload alone totals `8*256*I` bytes over the fit; reductions reread it. NumPy-call and Python-loop overhead scales with P, while sorting scales with P log P. High-frequency pages affect per-step working set; singleton-heavy pages can instead make millions of small reductions expensive. Tiny-test or the previous T2I runtime cannot be scaled by page count alone.

The preflight should report P, I, frequency quantiles, largest local copy, the copy-byte formula and the count of reductions. Freeze a wall limit only after these quantities and any authorized bounded runtime calibration are available. A6hour or other timeout is a protective stop, not proof of feasibility. Preserve partial artifacts and an incomplete status on timeout; do not restart with a new budget or claim a complete map. Compact-control scoring and whole-domain fingerprinting are separate work phases with their own counters, not free preprocessing bundled into the greedy time.

## When—and only when—to consider packed CSR

If the reviewed representation cannot meet the chosen memory/time ceiling, a new implementation may transpose query-page CSR into page-query CSR using fixed-width offsets/query IDs. This removes Python per-page lists/keys. It must preserve exactly: frequency-descending/original-page-key ordering; sorted query IDs; decoded-bank touched destination order; quotas/untouched identity; integer cost and lowest-bank-ID ties; and the final directory. Do not add sampling, cap page frequency, approximate the max/sum, recolor untouched pages or change the proposal objective to make it fit.

Keep the reviewed Python implementation as the parity oracle. Before any real fit, require full-directory equality on synthetic one/two-file cases, crossing/namespace fixtures, all relevant tie/quota cases and a separately authorized bounded **real-membership** fixture, with identical per-step bank choices. Measure packed construction/sort buffers and report the same I/P work. A packed version is an implementation adaptation, not a new optimizer. No rewrite is justified until B metadata establishes that it is needed.

## Current launch decision

Not ready: final B training-only I/P/H and wrapper buffer lifetimes are pending. The next authorized artifact should be that compact preflight report, not a fit process. Once it exists, select16GiB versus24GiB from an explicit peak budget and enforce one-thread/resource/output limits. Retain the existing algorithm if it fits; otherwise obtain review for the minimal packed implementation and its exact parity tests. No actual1B fitting authorization follows from this memo.

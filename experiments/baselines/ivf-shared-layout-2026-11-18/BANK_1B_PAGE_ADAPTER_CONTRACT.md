# Ordinary bank placement on actual1B page incidences

Source-only contract for the runner owner; no implementation or launch. This adapts the unchanged ordinary greedy mapper's input representation, not its objective or a new algorithm. References are `baseline/bank_one_layout.py`, `DEVICE_DESCRIPTOR_FRONTEND.md`, `STRUCTURAL_LAYOUT_1B_CONTROL.md` and the legacy page-address replay.

## Address domain and page directory

The existing mapper assumes a dense record→page array with exactly five records/page and `bank=page%256`. Neither assumption describes132-byte records, crossings and two file namespaces. Do not synthesize a1B record map to satisfy that API.

For a logical raw byte key `A=(file<<50)+byte_offset`, split each selected132-byte interval at4KiB boundaries **before mapping**. Its logical page key is `K=(file<<38)+floor(byte_offset/4096)`. The frozen legacy mapping is `bank=K%256` and `channel=bank%16`; the file bits vanish in these moduli. A crossing record contributes both pages, once each per query, even if another record already touches one of them. Preserve the new-global-position request order and first-appearance ordering separately from sorted training membership.

Use a dense directory index solely as an encoding of valid physical slots. If metadata verifies each raw file is a contiguous page-aligned extent of L0/L1 complete pages, define `index(file,p)=p` for file0 and `L0+p` for file1; inverse decoding compares with L0. Validate actual file sizes, offsets, complete-page coverage and all referenced extents first. Do not silently pad a partial last page or include an unbacked extent. If those premises fail, a separately bound rank/unrank table over valid complete-page extents is required, with its metadata charged; stop instead of assuming contiguous storage.

Directory `D[index(logical file,page)]` stores a physical dense slot index. **Bank is decoded physical page offset modulo256, never dense index modulo256.** In particular L0 need not be divisible by256. Each sector retains its original within-page offset, and its wire/software byte key is rebuilt from the decoded physical file/page. The two pieces of a crossing record can become nonadjacent or land in different files.

Freeze the primary domain as a global permutation of the two files' valid page slots, allowing cross-file page moves. This preserves each physical file's allocated length because every destination slot is occupied exactly once, but requires rebuilding both raw files and supporting file changes in the descriptor. Existing cells/PQ ranks remain logical; original source-file parity is no longer the destination-file rule after lookup. File namespaces are software storage identities, not a claim about hardware channels. A within-file-only variant would impose extra quotas and is a different explicitly restricted comparator, not a silent substitution.

Store one little-endian uint32 entry per slot only after proving `L0+L1 <= 2**32` and every entry is in range. The largest valid value is then `total_slots-1`; no sentinel is needed. Directory bytes are exactly `4*(L0+L1)`, plus actual extent/decoder metadata and alignment. Verify the actual counts before publishing a numerical footprint. Offline inverse permutations and construction state are separate; no per-record locator is introduced. Untouched logical slots map to themselves.

The root's subsequent read-only file-stat inventory, `bank_directory_metadata_inventory.json`, reports file-page counts16,451,142 and16,316,797, total32,767,939; a uint32 directory alone is131,071,756B. Both file lengths are4096-aligned and the total fits uint32. File0's page count modulo256 is70, so the dense-index bank bug is material. This checkpoint has not validated every cell extent or performed a GPU allocation; decoder/alignment and all runtime buffers remain separately charged.

## Input adapter and unchanged greedy semantics

Input is CSR `query_offsets, logical_page_indices`: each training row contains sorted unique actual pages after geometric coordering,132-byte crossing expansion and validated slot encoding. Bind source query IDs/order, actual native policy, candidate/score hashes, geometry hashes and page-inventory hash. Only the verified1917 training rows enter fit;64 evaluation rows never choose a parameter or destination. Fixed-ID and legal coorder traces remain separate artifacts.

Build page→training-query memberships from that CSR. Define page ordering by original namespaced page key; with contiguous file0 then file1 indices this equals dense order, but do not assume that for a general extent table. Match `bank_one_layout.py` exactly:

1. Process touched logical pages by decreasing number of member queries, then ascending original page key.
2. For each bank b, form destination slots from **touched original pages whose decoded bank is b**, sorted by original page key. Their lengths are exact quotas; untouched slots are not borrowed.
3. Maintain current per-query/per-bank page counts and bank assigned counts. For the current page's member rows compute `(max_rows(load[:,b])*1024 + sum_rows(load[:,b]))*1000000 + assigned[b]`; choose lowest bank ID on ties, masking exhausted quotas. Preserve the source's integer arithmetic after checking range; do not replace it with the newer joint-resource objective.
4. Assign the next slot in that bank's ordered slot list; increment every member query's load for that bank. Finally verify touched-destination bijection, full permutation, quotas and untouched identity.

The page set and sector masks are unchanged by this permutation. Training membership counts pages, not vectors, sectors or repeated occurrences. The source's five-record occupancy check is replaced by **whole-page payload identity/permutation** checks. A page containing parts of crossing records is a byte block and must move intact; reconstructing records for scoring must use both translated pieces.

## Finite compact control: affine plus blockwise XOR

Keep original stripe as a visible reference. Affine rules alone omit ordinary XOR address swizzling and are insufficient for the claimed strong compact control. Retain the finite affine family below and add the explicitly reversible blockwise XOR family; neither family is a new mechanism or an exhaustive search over compact mappings.

The affine component uses `p'=(a_f*p+b_f)%L_f` independently per file. Require `gcd(a_f,L_f)=1`, known bounds and sufficiently wide arithmetic; this is a genuine bijection with constant-size parameters and no directory.

Before fitting or reading evaluation outcomes, freeze at most eight candidates: identity; file1 shifts by1,64,128 with file0 identity; stride3 on file1 only; stride17 on file1 only; strides(3,17) on(file0,file1); and strides(17,3). Stride cases use zero offsets and are omitted if not coprime to the actual file length; deduplicate identical mappings. All candidates preserve file capacities. This small family checks relative file phase and multiplicative spreading; when a case merely renames banks it should produce unchanged max-bank cost, not a fabricated optimization.

For the XOR component, let `full_f = floor(L_f/256)*256`. Pages `p >= full_f` remain unchanged. For a page in a complete block write `r=p//256`, `b=p%256`, then map

    p' = 256*r + (b XOR h(r,f)).

The block number and file stay fixed. For any fixed block, XOR by an8-bit mask permutes0..255 and is its own inverse. Applying the same mapping twice therefore restores p; untouched tail pages never collide with complete blocks. This proves per-file bijection for arbitrary file lengths, without padding, cycle walking or extra slots. It uses decoded file-local p, not concatenated dense index. Reassemble dense directory indices only after transforming p.

Freeze these four base masks, each with file phase either0 or128 (eight parameter pairs total, one identity overlapping the affine reference):

    g0(r) = 0
    g1(r) = r & 255
    g2(r) = (r >> 8) & 255
    g3(r) = (r & 255) XOR ((r >> 8) & 255)
    h(r,f) = gk(r) XOR (phase if f == 1 else 0).

This includes identity and the ordinary low-row-bit XOR control without a seed sweep. The high-row and mixed-row masks cover a second fixed address scale; relative file phase provides a bounded two-file variant. Do not compose all affine and XOR choices into a larger Cartesian search or add masks after evaluating64 queries.

`g0,phase0` is identity. A constant XOR applied to every complete block in both files would be only a global bank relabeling (apart from identity tails); it is not the useful row-dependent case. `g1/g2/g3` can map equal original bank indices in different rows to different banks, and can also merge previously different banks. Thus these rules generally change per-query bank load; the effect need not be beneficial. The nonzero file phase changes relative alignment between the two files and is not a global relabeling when a query touches both. The chosen phase128 leaves the low four channel bits unchanged; row masks can change those bits, so channel loads must also be evaluated. On a restricted workload where a mask is constant across all touched blocks, its effect may reduce to a relabeling; report that rather than assume a gain.

Choose one candidate from the fixed union of affine and XOR families using only the1917 training page-incidence rows under mean `max(16320*max_bank+1024,16320+1024*max_channel)` ticks, with one tick1/6000us and identity-first deterministic ties. Freeze the remaining tie order by family and the enumerated parameter order above. This is the already declared full-page resource proxy, not event-model latency and not a replacement for the ordinary greedy mapper's cost. Record all training scores and selection cost, including duplicate/invalid cases; then freeze the winner's parameters and code before any64-query comparison. Keep identity and low-row-XOR reference results visible regardless of winner. Native XOR/affine translation overhead is separately charged, and tails follow the frozen identity rule. The trained directory and compact-content directory ablation use the same table size and kernel path. A win over this finite family is not a proof against all computable hash/stripe functions; retain the family scope in claims. Do not expand offsets/seeds after inspecting64-query results, and do not describe the affine-only result as the strongest compact comparison.

## Minimum remote tiny/parity tests before a fit

- One-file, five-record/page fixtures reproduce the old mapper's exact destinations, page ordering, ties and quotas from identical memberships.
- Two files with L0 deliberately not divisible by256 show that file1 page0 uses bank0, not `L0%256`; directory encode/decode roundtrips all slots.
- 132-byte records at offsets near a4KiB boundary contribute two distinct pages; overlapping records deduplicate pages and sectors. All reconstruction bytes/IDs match after a cross-file page permutation.
- Include untouched pages, exhausted/zero bank quotas, shared-query pages and unequal file sizes. Verify the global permutation and untouched identity; reject out-of-range/partial-page inventory and duplicate training memberships.
- Validate every compact case over a small entire domain, noncoprime rejection, modular-overflow guards and bank-relabel invariance. No assumed probability argument substitutes for a bijection check.
- For XOR, test file lengths0,1,255,256,257 and multiple complete blocks plus a tail; verify full permutation, self-inverse mapping and unchanged tails. Include equal-bank pages in two different rows to show low-row XOR can change collisions, high-row differences crossing row256, mixed-row masks, both files/file-phase, and the distinction between bank and low-four-bit channel changes. Identical input pages must translate identically across training and serving implementations.
- Independent full query-page recomputation from translated addresses matches mapper/replay membership and bank/channel loads. Request order follows the same original coorder record sequence in every arm; training sorted CSR does not become a new serving schedule.
- Directory32-bit boundary/range checks and crossing-piece assembly are tested independently of the greedy score. Full directory bytes are allocated before producer sizing in any later native test, even if tiny traces touch few entries.

Source/hash review and these remote tiny tests precede any fitting authorization. This contract does not change the geometry function, generate a new learner, claim an oracle optimum, or establish physical HBF/end-to-end benefit.

## Completed synthetic validation

Independent source review identified and corrected silent float-to-integer truncation in public slot APIs and a cost-overflow check occurring after NumPy multiplication. The frozen library now uses strict `operator.index` inputs and a Python-integer sufficient cost bound before multiplying. These guards reject unsupported domains without changing the mapper's cost or compact candidate family.

The single authorized cloudsys01 synthetic test completed in4.118s, exit0, with1CPU/2GiB/180s bounds. Library SHA `b9e7ae1f87ea35c623e5d2419e7ea643286604186ad90a626e4bbbba5d207fc2`, test SHA `39453923322e7a668195bdcc4ccafcfc6f5350ce047aac17c31534e9ed7428fc`, unchanged legacy mapper SHA `22e6f602e587a42ae0b372b36098bc1d2aa26608bc49573a5d054e6a1d27da20`; all hashes matched before and after execution. Exact legacy destination parity, two-file crossing payload reconstruction, compact permutations/tails, first-appearance-to-sorted-CSR bridging, strict-integer rejection and unsafe-cost-domain rejection passed. Remote `bank_page_adapter_selftest_v1/` retains logs and fixtures; local `bank_page_adapter_selftest_result.json` and `bank_page_adapter_selftest_provenance.json` contain only aggregates/provenance.

No1B data fit ran. The Python dictionary/list membership representation requires a separate memory estimate from actual Stage-B incidences and touched pages; passing a2GiB synthetic test does not establish full-scale feasibility. Any later CSR implementation must retain exact ordering, quotas, cost and tie semantics and receive separate parity validation before use. Do not replace the implementation silently after an out-of-memory failure.

# cuVS ADC ties: independent fairness review

Requiring identical ADC boundary ties is correct for an identical-candidate selector control, but is too restrictive as a universal eligibility condition for a matched-quality ANN baseline. A cuVS policy with arbitrary ADC boundary ties and final exact raw `(integer distance, original ID)` reranking is legitimate. It needs its own quality validation, candidate traces, memory accounting and integrated producer timing. The frozen input-position policy's qualification and layout trace cannot be transferred to it.

The corrected, upload-fenced `resident6/cuvs_control_v5/results.json` measures query-local selection on canonical6B score arrays, not the actual resident8B pipeline. Earlier v4 lacked an explicit default-stream input upload fence before nonblocking-stream use and is superseded. Ordinary warm CUDA medians in milliseconds:

|Query / R|Custom exact|Bare cuVS|Repair only|cuVS + repair|
|---|---:|---:|---:|---:|
|1793 /20k|1.433280|1.796096|1.206272|2.998272|
|1793 /50k|1.329152|1.687552|1.118208|2.795520|
|111 /20k|3.234816|2.602016|2.143232|4.745120|
|111 /50k|3.402752|2.822144|2.321408|5.136384|

Bare cuVS is faster on q111 and slower on q1793. These are selection-phase comparisons, not interchangeable with captured whole-query producer timings. Installed C API graph capture failed in the earlier control; a serving implementation must account for its actual dispatch path and RMM workspace. The existing result checks selected values against indexed inputs and the exact kth threshold, but the new dump should additionally check unique indices, inclusion of every strictly lower score, and that any set difference lies at the threshold.

## Repair implementation assessment

`Control.fix()` reduces the returned R values to a threshold, scans every input score to count less/equal values, prefixes block counts, then scans every score again to compact the entire exact result. For q111 this means two passes over16,358,778 scores in addition to cuVS itself. Each count block uses eight shared-memory reduction barriers; compaction uses a two-array Hillis-Steele scan with repeated barriers. The block-prefix kernel is a single CTA with each thread handling a contiguous chunk, producing strided accesses across threads. These are concrete possible costs; no per-kernel timing was collected, so their individual contributions are not measured.

This is a straightforward bounded implementation, not an optimized lower bound. Standard alternatives include efficient block scans, multi-block prefix primitives, and retaining cuVS's strictly-better outputs while repairing only threshold ties. Even the latter must discover enough lowest input-position ties and pay for that work; it cannot assume arbitrary returned ties are the desired ones. None is a proposed research mechanism. The measured2.3ms repair overhead cannot justify an impossibility claim for exact tie semantics.

## Minimal next check

The baseline agent owns a short serialized GPU dump using the same existing q1793/q111 score arrays at R20k/R50k. It will report actual raw cuVS candidate differences and emit separate positions/route/address artifacts. The data agent will apply integer-L2/original-ID raw reranking and page accounting. This does not access confirmation queries or change old traces. If promising, root should explicitly freeze and qualify the new policy over the existing validation set before any held-out comparison. For8B, first establish a legal integrated full/tiled cuVS strategy under actual corpus, raw-staging and RMM memory costs; query-local6B timing alone does not establish that.

## Separate native integration

Separate `cuvs_native_producer.py` and `test_cuvs_native.py` reuse canonical ResidentProducer setup and full/tiled ADC. Tiled cuVS merges previous winners with each new chunk and carries explicit global input IDs; arbitrary threshold ties are retained. Every validation prefix checks unique IDs, exact score bits, the kth threshold and inclusion of all strictly lower scores. Timed repeats validate each actual output independently and save separate raw-address artifacts, allowing tie nondeterminism to remain visible.

The draft limits execution to q1793/q111 at6B/R50k or8B/R20k. It reuses complete-file, codebook, route and terminal provenance gates, and checks whole CPU reference score SHA against the prior native result. It does not read GT or confirmation data. Ordinary whole-pipeline CUDA and wall intervals include setup, H2D, ADC, API dispatch and merge work. Raw staging remains separately allocated and unexecuted; there is no capture or free aliasing claim.

Additional workspace is `4N+12R` bytes for full selection, or `4T+24R+4` for tiled selection, plus measured RMM allocations. RMM uses a StatisticsResourceAdaptor over a hard LimitingResourceAdaptor; constructor signature was checked against the installed declaration. Defaults reserve16MiB for RMM and8MiB for driver headroom. Both reserves are explicit options. These conservative defaults are an interface safety choice, not a claim that excluded larger tiles/full scores cannot physically fit.

After source review and an explicit upload fence, the two-query6B/R50k and8B/R20k native interfaces completed with these defaults. All14 plans passed fullscore/prefix checks; all three repetitions per plan returned the same sets as the stable custom reference on these two queries. This does not qualify arbitrary ties generally.

|Corpus / query|Best tested plan|CUDA median|Wall median|
|---|---|---:|---:|
|6B /1793|full|2.385088ms|2.410903ms|
|6B /111|full|3.794944ms|3.818647ms|
|8B /1793|4M tile|2.678016ms|2.702077ms|
|8B /111|4M tile|4.133024ms|4.157259ms|

The8B default reserve admitted only1M/2M/4M tiles;4M measured RMM peak was2,123,008 bytes. The6B8M tile peak was4,235,008 bytes and full q1793 peak4,259,584 bytes. These observations motivate reviewing smaller explicit reserves before calling the8B strategy strongest. Raw staging remains allocated, unexecuted; timings are warm ordinary producer launches with concurrent CPU validation, not E2E. Sources and aggregate results are separate from immutable custom controls: `cuvs_native_interface6_v1.json`, `cuvs_native_interface8_v1.json`.

Root subsequently approved one finite8B rerun with6MiB RMM hard cap and2MiB driver reserve, retaining separate raw staging and the same source. It completed all seven legal plans without allocation failures. Full q1793 and8M tiles now fit; measured peak RMM was4,259,584 bytes. Best tested ordinary producer medians were full q1793 **2.382144ms CUDA /2.405361ms wall**, and8M q111 **3.884192ms CUDA /3.908150ms wall**. All21 repeated candidate sets equal the stable custom reference. Evidence: `cuvs_native_interface8_reserves6_2_v1.json`. This proves these finite actual-corpus plans work, not universal capacity or a qualified arbitrary-tie policy. A separate0.38s CUDA property-query context briefly overlapped startup and exited; there was no allocation failure. This is disclosed rather than treating the run as isolated timing.

The data agent independently reranked all18 outputs of the initial8B interface: exact raw addresses and original-ID ties agree, strict/distance recall1.0 for both queries. The two-query candidate differences are therefore zero in the tested samples. Long native SAME2000 qualification remains a separate stable-custom-selector run; cuVS does not inherit it merely because these samples agree.

# Full-corpus GPU benchmark audit

The authoritative implementation is `gpu_full_resident_v6.py`. It allocates the actual 1B-vector code corpus (4,000,000,000 or 6,000,000,000 bytes) on kexin-server, gathers codes directly by global cell offsets, and includes route/query H2D, GPU metadata construction, LUT construction, ADC and exact radix top-R in the timed graph. CPU coarse routing, host input packing, raw reranking and HBF service are outside this timing. Host input packing is reported separately. This is a candidate-generation measurement, not a measured HBF system.

V6 explicitly retains the FAISS PQ owner, checks the canonical centroid hash, preallocates all visible GPU workspaces and retains private pools for captured internal scratch. Every query checks ordinary execution against captured execution over the complete score array; CPU ADC numerical agreement and top-R overlap are recorded. All retained queries' full-score and selected-position hashes are checked again after the query sequence. Cold trials flush 256 MiB outside the timed interval; the four-query sequence is reported separately.

Earlier results must not be silently reused:

- Full-resident six-byte versions through V4 used `vector_to_array(read_ProductQuantizer(...).centroids)`. The temporary FAISS owner can be destroyed before copying the referenced vector. A remote ten-load audit found eight corrupted centroid floats in five loads. These six-byte measurements are invalid. The full-code builder retains its PQ object and is unaffected; the CPU full-code evaluator was separately corrected and restarted by its owner.
- V3 also lacked explicit ownership of all captured temporary arrays. Its occasional successful runs do not establish correctness; retain them only as debugging evidence.
- V2 checked each final cold output but did not revalidate outputs after the multi-query sequence. Its sequence correctness was unverified. Use V6 instead.
- Query-local earlier GPU probes retained PQ model objects and are not automatically invalidated by the temporary-owner bug. Their distinct residency and timing limitations still apply.

The four diagnostic queries are 2817, 5097, 6824 and 6215. They do not establish population recall or a validation-selected operating point. A separate fixed 16-query validation timing sample uses seed 20261118 and the first sixteen entries of a permutation of IDs 0–1999; it does not replace the full 2,000-query quality evaluation.

Raw candidate positions, physical addresses and vectors remain on the remote servers. Local artifacts contain source code, hashes, quality aggregates and timings only.

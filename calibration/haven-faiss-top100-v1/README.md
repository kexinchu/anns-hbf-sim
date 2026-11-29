# Native IVF-PQ top-100 and multi-pass correctness closure

HAVEN arXiv:2603.01175v1 section 4.1 evaluates recall@k=100, while the earlier real-library fixture returned at most 32 candidates and reported Recall@10. This increment covers the metric and multi-pass mechanism, not the paper hardware/performance configuration. Source: https://arxiv.org/html/2603.01175v1#S4.SS1

Using the same serialized CPU FAISS IVF-PQ index, training/base/query streams, query-specific scalar integer distances and 1024-row synthetic database, probe all 16 lists and request 128/512 candidates. This avoids missing-candidate sentinels; it is a declared test setting, not tuned paper Nprobe. Both configurations execute the complete bounded two-frame EventLab reranking path with packed-v1 at explicit 47 GB/s. The independent full-pipeline reference checks top100, lifecycle, sorting and link reservations.

128 candidates: Recall@10 [0.9,0.8], Recall@100 [0.65,0.59]. 512 candidates: both metrics [1.0,1.0]. Two queries only; no billion-scale recall qualification. Modeled sort times are 36000/108000 ps (one/three passes under our model), not measured ASIC latency. All new results match exact candidate-restricted scalar sorting. Six new negative checks reject truncation to ten results, corrupt score and incorrect query, bringing the full suite to 21. Existing packed outputs unchanged. Raw traces, inputs, approximate search outputs, full top100 GT and status retained.

No fitting, paper curve reproduction, hardware calibration, GPU execution or performance gate enabled. Reproduce via tests/haven_faiss_closure.py using requirements-faiss.txt. Existing faiss-closure CI executes this extension. Prior source assets and serialized index are pinned in provenance.json.

# Native CPU FAISS closure with packed-v1 transport

Same training/base/query streams, serialized native IVF-PQ index and candidate inputs as haven-faiss-frames-v1; all raw bytes verified identical. input-identities.json pins the existing repository assets; no new fitting data. Batch and fixed-link bounded stdout/stderr remain exactly identical (eight files).

Four additional successful full EventLab executions: nprobe 1/4 x explicit 1/47 decimal GB/s, two distinct queries each, 32 candidates, 128-D u8 database. Each uses bounded frames2 and packed-v1 logical transport, explicit f64 query/u32 ID input and f64 score/u32 ID output. Full independent lifecycle reference plus scalar integer query-specific reranking checks pass; peak frame use is two. Five added negative checks reject four wrong-query references and one actual wrong-page producer run; total closure negative checks 15. The wrong-page run exits zero, so exit status alone is insufficient.

Recall@10 remains [0.2,0.0] for nprobe1 and [0.4,0.4] for nprobe4. These low-quality synthetic fixture results are retained; this is not a qualified ANNS baseline, GPU run, hardware calibration, or paper curve reproduction. Rates are synthetic functional stress inputs, not fitted or held-out paper observations. No performance experiments enabled.

Replay: /path/to/pinned-python tests/haven_faiss_closure.py BUILD/haven_online_probe OUTPUT (requirements-faiss.txt). Existing faiss-closure CI job runs this extended script. Raw new output, status and wrong-page data are archived here; source assets remain under haven-faiss-frames-v1.

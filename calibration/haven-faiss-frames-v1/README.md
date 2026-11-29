# Native FAISS candidates through bounded streaming rerank

Same generated training/base/query streams and IVF-PQ parameters as haven-faiss-v1; no parameter fitting. Native CPU FAISS 1.16.0 and NumPy 2.4.6. Both nprobe=1 and 4 replay identical native candidate IDs and vector bytes through legacy batch and mac32-stream-frames2-v1. The independent Python lifecycle/resource checker uses scalar integer distances from actual query/base bytes. Both paths match exactly; maximum two in-flight/resident frames per job. Ten negative checks reject bad scores, query mismatch and actual wrong-page injection, in addition to existing scalar checks.

Recall@10 remains [0.2,0.0] / [0.4,0.4]; this is a synthetic functional fixture, not a qualified ANNS baseline. No GPU execution, hardware calibration or paper timing reproduction. MAC timing and frame capacity remain explicit model assumptions. The reference observes media readiness rather than predicting NAND latency. Performance experiments remain closed.

Reproduce: `/tmp/anns-faiss-closure/bin/python tests/haven_faiss_closure.py /tmp/haven-bounded-check/haven_online_probe OUTPUT`. Source input generators are versioned in that test. Binary base/query files are represented by lossless .u8.gz archives, serialized index by index.faiss.gz. Existing v1 evidence remains unchanged.

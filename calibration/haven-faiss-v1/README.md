# Real CPU Faiss IVF-PQ to online EventLab closure

Baseline simulator: `015cf07`. This is a small **synthetic functional closure**, not a performance or recall qualification workload.

Pinned optional dependencies are in `requirements-faiss.txt`: Faiss CPU 1.16.0, NumPy 2.4.6, packaging 26.4. The isolated setup initially selected yanked NumPy 2.4.0; the index warned of a compatibility bug, and it was replaced before running tests. The final manifests record 2.4.6. No existing user Python environment or GPU was modified.

The pipeline follows the native [Faiss IVF-PQ tutorial](https://github.com/facebookresearch/faiss/blob/main/tutorial/python/3-IVFPQ.py): construct `IndexIVFPQ`, train, add, then search. There are 16384 training rows, 1024 indexed rows, two independent queries, dimension 128, nlist 16, M16/8-bit PQ (16-byte codes), one CPU thread, and frozen nprobe values 1 and 4. Independent RNG streams generate training/database/query values; all inputs and the serialized index are retained. This separation is algorithm training/test separation, not HBF calibration fitting/holdout evidence. No simulator parameter was fitted.

Actual returned 32 candidate IDs per query are submitted to the full online HostDriver/DeviceDriver path with distinct per-job queries and real-byte sidecar pages. Independent scalar integer full-database distances validate Faiss FlatL2 distance results and establish canonical `(distance, ID)` ground truth. Every simulated candidate distance and selected output is checked against that independent reference. Reloading the serialized IVF-PQ index must reproduce its candidate IDs and approximate distances exactly in the same environment. Numerical ground truth is independent of Faiss; the IVF-PQ algorithm itself remains the trusted library, not a newly independently implemented search algorithm.

Results: nprobe=1 Recall@10 is [0.2, 0.0]; nprobe=4 is [0.4, 0.4]. Exact reranking agrees within each actual candidate set, and its recall equals canonical ground-truth coverage in that set. These low recalls are retained, not tuned away or declared qualified. Five negatives reject corrupted scores, wrong query-specific references and actual wrong-page bytes despite successful process exit.

The first attempt failed an unnecessary assertion that all 1024 distances were unique: the second query has two duplicated distance values. The failure log and partial run are preserved. The correction uses explicit lexicographic distance/ID ordering, which gives a total order and makes candidate-coverage equality valid even with ties. Data, candidate IDs, distance checks, and recall definitions were not relaxed or changed.

The full-library Linux ASan/UBSan replay uses the saved actual Faiss candidates and original bytes, not a new Faiss training run on Linux. Fresh Linux Faiss construction/search is a separate CI job. Its result must be read independently of local success. CTest exposes this optional closure via `ANNS_FAISS_CLOSURE=ON` with the pinned environment as `Python3_EXECUTABLE`.

Limits: training and coarse/PQ scanning execute on CPU outside the EventLab clock. Simulated ingress does not include measured candidate-generation time. Candidate data remain in a sidecar rather than OCP wire payloads. This does not close GPU/HBM integration, cross-stage recovery, billion-scale recall, physical timing calibration, or HAVEN paper-curve reproduction. All performance gates remain false.

The two sanitizer replay stdout/stderr traces are byte-identical to the corresponding local runs, and replayed base/query bytes match the archived gzip inputs. This establishes build/platform equivalence for these saved candidates only.

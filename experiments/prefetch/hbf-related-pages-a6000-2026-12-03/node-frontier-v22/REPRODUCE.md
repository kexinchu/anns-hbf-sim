# Reproduce v22

Use the original cloudsys02 remote dataset and v21 paths.bin/queries.f32. Build CPU extractor with `g++ -O3 -ffp-contract=off -std=c++17 -fopenmp features.cpp -o features`. Run `./features`, then `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 train.py` to materialize the sorted original features.npy. Run `python3 augment_graph.py` and rerun train.py to fit the extended graph ablation, followed by confidence.py. All scripts use fixed query splits. Original binary extractor columns are columns.json (23 floats/row); features_extended.npy/timed_features.npy append direct_neighbor_support, page_parent_edge_support, best_linking_parent_rank.

For the original first diagnostic without incoming features, graph_incoming.npy must not exist. Its output is preserved under initial-outgoing-graph. The final train.py writes features.npy (23 columns) and features_extended.npy (26 columns) and uses only permitted feature indexes in models.joblib. Predictions are masks aligned with sorted features.npy.

Link queries.f32 and gt.u32 to the existing v21 remote inputs. GT is inherited only to satisfy setup; gpu_answer avoids using it for the new queries, and simulator output reports recall=null. Backend change from v21 is only this GT handling; v21 had already enlarged the query buffer to10176. Search kernels and scheduler are unchanged. Build GPU library/adapter with bash build_gpu.sh.

Run serially with no other measurement job:
`TRACE_ALL=1 FULL_WARM=1 PRESSURE_NORMAL_FIRST=0 python3 guard.py ./cosim_hbxim 1 5000 5032 0 0 timed-b1`
`TRACE_ALL=1 FULL_WARM=1 PRESSURE_NORMAL_FIRST=0 python3 guard.py ./cosim_hbxim 8 5000 5032 0 0 timed-b8`

Then `OPENBLAS_NUM_THREADS=1 python3 timing_analysis.py`; `python3 resource_audit.py 1 0 0`; `python3 resource_audit.py 8 0 0`.

Feature training and CPU replay were not run concurrently with timed GPU/simulator searches. Resource audit is the v20 verifier with filename and query-range changes only. No new prefetch mode is executed. Runtime dependencies remain under /tmp/anns-cagra-closure-20261202 and the paths embedded in build.sh.

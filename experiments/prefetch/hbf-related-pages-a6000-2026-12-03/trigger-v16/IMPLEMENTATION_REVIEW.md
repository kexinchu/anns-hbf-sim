# Implementation review

- Initial deferred-parent selection scanned frontier eligibility serially on thread0. Its results were correct under CPU replay, but B8 repeat0 control time was ~0.6905ms/query versus baseline ~0.4431ms and naive ~0.5328ms. These are diagnostic measurements only.
- Replace scan with parallel eligibility checks over128 frontier entries and block-shared atomicMin of rank. This selects exactly the same first unexpanded node, including score/ID ordering. Two block barriers delimit initialization and reduction. Read neighbor addresses only after selection; all source records belong to committed cached frontier nodes.
- top10 gate compares chosen[0] with only committed front[0..9]; all threads take the same branch, avoiding divergent returns before the existing barrier. No new kernel launch.
- Proposal history remains packed epoch/round, query-private. Selection excludes seen/current-demand and prior-round proposals; same-round duplicates are deduplicated atomically. Mode5 produces at most64 addresses and never marks its parent expanded.
- Read admission, scoring, merge, return and drain logic unchanged except enabling the existing mode3 mixed path for modes4/5. GPU selection and commit costs remain timed.
- Baseline is rebuilt and rerun in the same executable, not compared only to historical timings. Initial serial-selection measurements archived separately and not pooled.

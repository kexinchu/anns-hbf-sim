# Independent512 two-query state result

The authorized frozen replay completed in207.40s,183,144KiB peak RSS, exit0, producing7,168 rows:512 fixed background/target pairs ×7 actions ×idle/burst. No quality labels, raw vectors or GPU work were accessed. Pairing, model and sources were frozen before execution; the full driver differs from the development driver only in its1800s budget.

## Actual state effects

| Action | P mean us | Idle prefix us | Burst prefix us | Mean state penalty us | Busy at raw-ready /512 |
|---|---:|---:|---:|---:|---:|
|Fixed R20k extraction|447.745|587.510|593.031|5.520|77|
|Fixed R50k extraction|450.963|685.071|690.502|5.431|85|
|Fixed R100k extraction|453.124|779.238|784.844|5.606|85|
|Actual closed-loop fixed|487.163|721.271|724.069|2.798|42|
|Actual closed-loop N-only|486.761|674.317|677.045|2.728|46|
|Actual LAET transfer|825.505|1059.117|1059.117|0|0|
|Actual confidence|916.831|1138.666|1138.666|0|0|

Prefix here is measured from the target's own GPU start through modeled response completion. The full artifacts also report application latency: in the declared two-query burst, both applications arrive at0, so target GPU waiting is retained there. These are conditional producer-plus-model values, excluding routing/raw GPU rerank/physical receiver and hardware HBF. Extraction fixed-arm timing and separately measured actual closed-loop timing are distinct endpoints/runs; their differences are not assigned to a mechanism without further evidence.

There are **zero fixed-R pairwise cost-order reversals** between idle and burst. The mean per-query range of state-induced cost shifts across the three fixed-R actions is1.704810us, maximum39.717333us. Across all seven actions it is6.373888us; that includes feature-induced later release of learned-policy requests. These ranges describe perturbation of the action-cost matrix, not achieved quality-qualified adaptation or a measured E2E speedup.

Maximum background completion delay is3.104us; it is reported rather than hidden. LAET/confidence encounter no remaining storage queue because their longer producer paths allow the background to finish. Their larger overall prefix shows why eliminating queue waiting by doing more prior work is not itself a win.

The frozen workload establishes nonzero but limited loaded-state effects; it does not establish that bank state never matters. It is a modeled two-query burst with actual requests and a same-GPU FCFS producer, not a natural arrival trace or sustained-load experiment. The oracle/policy quality join remains a separate analysis; this report consumed no test quality.

Bindings: test extraction `20e14094abe882ba380c45224b30856f657cb204ff6c36ec7ad661ecf537fcfe`; actual serving `6b9c7a94703d5ba0c3a0450d15bf4f066bc9795c7b2c0881d4180baef9593734`; policy `f71959b4ae91c25ed9dba42b5ddd6230b636e356637f83814204abb882b1139f`; replay freeze `1348ab48d08d8d782898a7d8dc500c68073d6551f4213d4a01872f313e281b27`; replay complete `fe1280428aa18638b44fac06ae93e89cc27f0360643fa42fe5439a58d2f65c2c`. Remote `resident6/two_query_bank_test512_v1/`; local `two_query_bank_test512_compact.json`.

# 免费评分残余：条件 oracle 分解

固定原16 MiB PQ8t占用（8 B/vector、1976 raw-cache pages、pin=0、window=128）、原Gorder/Porder bank映射、同256 query、同wave-entry与共同exact-distance F(n)。所有代码/参数/状态资源不变，评分与prep设零只是本节条件假设；sense、整页传输、credits、bank buffer与错误预取仍付费。这是旧fresh前256的事后机制诊断，独立确认由另一个冻结实验完成。

不会把下面的条件效应相加成百分比分账。父排序、宽度、ready分支、页用途、页顺序和bank调度会互相改变预取完成时间及cache状态。

## gorder：局部四格与关键条件效应

|对照（正数=节省）|均值us|配对95%CI us|
|---|---:|---|
|conditional_gap|37.970|[35.904, 39.927]|
|next_parent_at_k2|9.374|[8.511, 10.228]|
|page_membership_fixed_pq_k2|1.411|[1.176, 1.658]|
|joint_parent_and_filter|10.783|[9.815, 11.712]|
|parent_filter_interaction|-0.002|[-0.271, 0.257]|
|pq_width_2_to8|8.531|[7.727, 9.364]|
|future_parent_width_2_to4|1.970|[1.556, 2.358]|
|same_full_union_filter_gate_on|29.045|[26.673, 31.428]|
|deadline_after_filter_gate_on|2.853|[2.394, 3.293]|
|deadline_after_filter_gate_off|5.104|[4.697, 5.513]|
|gateoff_top2_no_queue|-24.668|[-26.255, -23.068]|
|gateoff_top2_with_queue|6.401|[5.915, 6.890]|
|queue_coverage_given_gateoff|33.534|[32.352, 34.710]|

|策略|延迟us|sense/query|错误预取pages/query|ready波/query|有用候选因window未admit次数/query|
|---|---:|---:|---:|---:|---:|
|ordinary|160.685|844.77|142.17|42.62|2.16|
|free|149.802|893.66|191.06|44.18|4.93|
|perfect_parent_k2|140.429|877.81|175.21|44.69|6.81|
|pq_k2_filter|148.391|702.59|0.00|44.26|0.61|
|next_k2_filter|139.019|702.59|0.00|44.96|0.46|
|pq_k4|143.087|1156.39|453.74|45.46|5.31|
|pq_k8|141.271|1717.01|1012.05|45.45|40.55|
|future_k2|139.232|848.96|146.37|46.03|9.20|
|future_k4|137.262|1086.62|384.01|46.88|6.57|
|future_kall|140.696|2183.11|1473.63|45.36|226.63|
|pq_k2_gateoff_filter0|174.470|1120.66|418.07|26.53|0.00|
|next_k2_gateoff_filter0|156.352|1076.38|373.79|24.16|0.00|
|pq_k2_queue8|147.337|939.82|237.22|45.18|23.84|
|pq_k2_queue8_gateoff|140.935|1210.19|507.59|44.82|26.03|
|next_k1_queue8_gateoff|126.662|832.27|129.67|43.70|43.99|
|allunion_gate1_filter1_original|132.697|702.59|0.00|47.82|33.86|
|allunion_gate1_filter1_deadline|129.843|702.59|0.00|48.62|38.64|
|allunion_gate0_filter1_original|116.936|702.59|0.00|48.98|42.90|
|conditional_full|111.832|702.59|0.00|49.21|58.02|

## porder：局部四格与关键条件效应

|对照（正数=节省）|均值us|配对95%CI us|
|---|---:|---|
|conditional_gap|38.509|[36.391, 40.433]|
|next_parent_at_k2|9.195|[8.315, 10.062]|
|page_membership_fixed_pq_k2|1.259|[1.020, 1.484]|
|joint_parent_and_filter|10.442|[9.508, 11.352]|
|parent_filter_interaction|-0.012|[-0.290, 0.283]|
|pq_width_2_to8|8.339|[7.453, 9.235]|
|future_parent_width_2_to4|2.049|[1.697, 2.451]|
|same_full_union_filter_gate_on|29.243|[26.865, 31.596]|
|deadline_after_filter_gate_on|2.642|[2.235, 3.025]|
|deadline_after_filter_gate_off|5.257|[4.812, 5.693]|
|gateoff_top2_no_queue|-24.847|[-26.392, -23.233]|
|gateoff_top2_with_queue|6.315|[5.799, 6.817]|
|queue_coverage_given_gateoff|33.684|[32.409, 34.934]|

|策略|延迟us|sense/query|错误预取pages/query|ready波/query|有用候选因window未admit次数/query|
|---|---:|---:|---:|---:|---:|
|ordinary|161.931|858.22|144.42|42.61|2.61|
|free|150.954|912.50|198.70|44.09|5.92|
|perfect_parent_k2|141.759|895.92|182.12|44.80|7.87|
|pq_k2_filter|149.695|713.80|0.00|44.27|0.29|
|next_k2_filter|140.512|713.80|0.00|45.16|0.93|
|pq_k4|143.842|1181.48|467.62|45.27|5.58|
|pq_k8|142.615|1756.49|1040.34|45.19|42.57|
|future_k2|140.326|865.24|151.44|45.92|9.90|
|future_k4|138.276|1108.51|394.69|46.73|8.08|
|future_kall|142.581|2223.36|1502.84|45.04|236.63|
|pq_k2_gateoff_filter0|175.801|1141.79|427.99|26.67|0.00|
|next_k2_gateoff_filter0|157.485|1096.53|382.73|24.19|0.00|
|pq_k2_queue8|148.432|957.65|243.85|45.01|25.75|
|pq_k2_queue8_gateoff|142.117|1232.01|518.20|44.75|28.27|
|next_k1_queue8_gateoff|127.603|844.78|130.98|43.66|46.21|
|allunion_gate1_filter1_original|133.372|713.80|0.00|47.79|37.18|
|allunion_gate1_filter1_deadline|130.731|713.80|0.00|48.68|42.58|
|allunion_gate0_filter1_original|117.702|713.80|0.00|49.06|48.56|
|conditional_full|112.445|713.80|0.00|49.28|64.79|

## 应如何解读

1. 真next-parent oracle只把立即下一parent提升首位，第二位保持原PQ排序；仅在当前queue-min/frontier集合中选，未暴露节点不能凭空获得地址。每query只有初始化波不具备该地址；增加其余queue候选找回的nextparent次数为零。完整未来parent排序是另一种更强信息：知道后续首次pop顺序。未pop节点默认仍以原PQ顺序补足K，不隐式drop；drop-never是单独screen factor。

2. 固定top2的future-page filter只删将来从不访问的物理4KB页，同页其他vector将来访问仍保留。它绝不是补做普通visited过滤——原邻居列表已经排除当前visited/upper。固定top2删错页的延迟收益小，不能解释全部残余。

3. 更大的候选集合与future-use筛选组合收益大；盲目加宽会带来大量错误sense。future first-use顺序把never-needed放尾部，window受限时本身也会起软筛选作用。因此真正隔离“有用页间排序”的对照是先固定filter后的union，再比较原顺序与deadline顺序。K=all也不消除排序：每波/在途window仍有限。

4. ready gate不是单纯停止预测：它把top2切换成queue8。只关gate会失去queue覆盖，甚至免费评分也更慢；保持queue8再补预测则可能改善。Gate/coverage强交互，不能把关gate或“免费预测上界”直接当可实现收益。真实GPU预测常慢于mandatory F(n)，所以在ready波跳过额外评分有实际理由。

5. ready集合随反事实cache时序变化。所有CI基于相同query的总延迟配对；不把每种policy自己挑出的non-ready子集直接比较为相同总体。JSON保留相对固定free-reference逐波ready标签的flip统计。window遗漏是每波候选机会计数，同一页可能重复出现，并非独立漏页数；已resident/outstanding的页单独归为covered。

6. hardware_attribution.json另报告bank sense并行/slots反事实。在同条件free-to-page-oracle差距上，bank/slots只能解释约4.5–5.9us，绝大部分残余仍在选择/覆盖/时机组合。这不是可与本表主效应直接相加的独立贡献。

7. 免费K4/K8的改善不等于真实收益：后续远端实测K4/K8为2.679/3.629us，验证最优仍约165.36/166.07us，慢于调优普通预取。因果两阶段candidate及新的独立确认由独立artifact报告，不混入本oracle诊断。

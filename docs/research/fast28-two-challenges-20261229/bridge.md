To maximize sustained QPS under the constraints in Section 3.3, we aim to fetch one group of candidate pages from HBF while the GPU scores another.
为在第 3.3 节的约束下最大化持续吞吐量，我们希望在 GPU 为一组候选评分的同时，从 HBF 取回另一组候选页。

A refresh that delays the last page of a group can postpone both GPU scoring for that group and reuse of its HBM buffer for subsequent reads.
如果读刷新延误了一组候选的最后一页，GPU 可能推迟为该组评分，后续读取也可能更晚才能复用该组的 HBM 缓冲区。

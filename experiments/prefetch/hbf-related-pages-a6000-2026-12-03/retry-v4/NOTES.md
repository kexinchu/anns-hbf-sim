# 重试范围与版本说明

使用 optimized-v4 的 run.cu、kernels.cuh、base_main.cu、report.py、analyze.py、hbf_model.cpp；本地六文件 SHA256 与原 remote_manifest 一致。远端重新编译，未回退到早期 Python 选页和通用 lexsort。

新的整体重测比较21个实现/tile组合，规则固定为正常宽展开和质心关联16页；边数投票、归一化投票、来源覆盖规则的探索结论引用此前扫描，不能说本轮重新测了全部规则。

本地 anns-hbf-sim HEAD ea763b702e67242556de063b8cc00e79a61968b3 的新研究版覆盖驻留ANNS计费与多CTA情景，不能直接代替本试验的HBF页面事件模型。此次保留v4实际页面因果、有限QD/bank/link、双缓冲模型，并重做差分核验；没有改变其性能验收或声明硬件已校准。

服务器根盘满，首次nvcc临时文件失败。改用独立/dev/shm目录和TMPDIR继续，不删除其他任务文件。

当前查询集已被后续轮次使用，本轮是实现与结论复现，不是新选页算法的盲测。

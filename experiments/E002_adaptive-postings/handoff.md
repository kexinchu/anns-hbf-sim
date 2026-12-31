# T003 交接

- adaptive_budget 在 c58dd196480cca6343c08d92487a59fa3953a584 上完成 E002。写入此目录中的 README、实验元数据、配置、复算代码、分析与两次原始运行记录。
- [README](README.md) 记录全部命令。CLI 建立 prefix-001 和 media-001，依次执行 code/run.py prefix-001、analysis/summarize.py prefix-001、code/media_check.py media-001，均以 0 退出。版本和源哈希见各 run.json，输入清单位于对应 raw/。单 CPU 线程，GPU 0，独占本实验的结果目录。
- F010–F012 推导结果为同路由固定 34 列表 95.000%、9,662 页，冻结前缀策略 95.215%、7,568 页，节省 21.67%。模拟 HBF 等待节省 17.53 µs/批。95% 覆盖置信下界 94.54%，每批尾部收益较小。预登记主判据在本样本通过，部署保证待复核。
- 对接 code/online.py 的 Policy(counts, offsets)，传入按距离排序的 NumPy 头 ID 和平方 L2 分数，返回 B×64 有效掩码。只读取冻结参数文件。使用独立实验测真实接口的正确性和端到端代价。二阶段检查仅在已知首轮结果后执行，原参数未变。
- 完成独立报告后由协调者运行研究管理 CLI 的 validate . --experiment E002 --strict 并同步 PROJECT.md。

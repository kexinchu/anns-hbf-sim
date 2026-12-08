本轮执行限制：只允许在 cloudsys 或 kexin-server 运行实验。

本地仅用于读取/编辑源码、检查并关闭进程、SSH/文件传输和展示远端生成的结果。没有在该限制之后启动本地训练、模拟、测试、打分基准或数据分析。

已在 sandbox 外只读检查本任务的 HNSW、cheap-prefetch 和 streaming 进程；除检查命令本身外无匹配实验进程。三个工作 agent 也已核对自身旧会话退出。旧本地目录 hnsw-cheap-prefetch 保留为历史工件，不作为本轮远端重跑的性能证据。

执行主机：cloudsys01.engr.uconn.edu。工作目录：/home/kec23008/hbf-pq-prefetch-remote/。CUDA 测量限定 GPU 1；GPU 0 已有其他工作负载，未使用。kexin-server 在连接检查时返回 No route to host。

新确认查询额外排除旧本地 fresh_query_ids；模型、轨迹、计时、回放与最终分析均在远端生成。该目录仅接收最终远端工件的副本。

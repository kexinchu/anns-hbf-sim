# E034 运行与交接

从仓库根目录使用现有 `.venv` 和 LAION 30M 数据。运行清单固定了 E032 的命令流、两轮段发布延迟及原评分账单。[输入清单](configs/inputs.json) · [预登记和方法增补](configs/paired.json)

先生成绑定，再用这些绑定重算所有距离与有序 Top-10。性能入口会检查已完成的正确性收据、四份绑定的 SHA-256，并在每次重放后逐一核对绑定和撤销记录。使用新的运行标识，记录器会持项目 CPU 锁。

```bash
E=experiments/E034_bounded-page-reuse
tag=$(date -u +%Y%m%dT%H%M%SZ)
py=.venv/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
bind="$E/results/bind-$tag/raw"
score="$E/results/score-$tag/raw"
replay="$E/results/replay-$tag/raw"

"$py" -B "$E/code/record.py" "bind-$tag" cpu \
  "$py" -u -B "$E/code/replay.py" bindings '{raw}' &&
"$py" -B "$E/code/record.py" "score-$tag" cpu \
  "$py" -u -B "$E/code/scores.py" '{raw}' \
  --plan "issue_first=$bind/issue_first-hits.i64" \
  --plan "issue_confirm=$bind/issue_confirm-hits.i64" \
  --plan "publish_first=$bind/publish_first-hits.i64" \
  --plan "publish_confirm=$bind/publish_confirm-hits.i64" &&
"$py" -B "$E/code/record.py" "replay-$tag" cpu \
  "$py" -u -B "$E/code/replay.py" measure '{raw}' --bindings "$bind" --scores "$score" &&
mkdir "$E/analysis/$tag" &&
"$py" -B "$E/analysis/paired.py" "$replay" "$E/analysis/$tag"
```

原始收据记录命令、源码快照和输出文件哈希。初始 `bindings-001` 的两个空命中表未被旧记录器纳入哈希，`scores-001` 在打开输入时退出。E034 记录器已将空文件纳入归档，两次原运行均保留。完整链使用 `bindings-002` 和 `scores-002`。[初始失败](results/scores-001/raw/run.log) · [接收器微测试](results/receiver-unit-002/raw/run.log) · [保留载荷微测试](results/score-fixture-001/raw/run.log)

两项模拟器公共改动位于 E031 分段时钟和运行记录器。分段时钟提供可选的接收、提交与释放回调，记录器支持空文件指纹和按实验配置的超时。E032 原 FIFO 命令的回放使用原 GPU 事件，关闭复用时核对事件、槽、回传和 bank 计数。[接收器交接](handoff-receiver.md) · [数据核验交接](handoff-scores.md)

项目结构校验要求 `raw_paths` 中的文件非空。因此 `bindings-002` 收据的路径索引单独订正，原收据逐字节保留。十个原始文件全数重新核对 SHA-256，六个空流保留在 `raw_sha256` 中。后续记录器采用相同的索引约定。[原收据](results/bindings-002/run.original.json) · [索引订正](results/bindings-002/run.json)

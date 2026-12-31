# T002 交付

- 执行者 media_sweep，基线 c58dd196480cca6343c08d92487a59fa3953a584。状态 DONE，H001 supported，等待协调者登记独立验证。
- 写入范围为 E001 目录内 README、实验元数据、code、configs、results/sweep-001、analysis、figures 和本文件。完整命令、时间、环境与物理地址来源见 [run.json](results/sweep-001/run.json) 和 [SHA-256 清单](results/sweep-001/raw/input-sha256.json)。
- CLI 建立 sweep-001、单线程重放、分析及局部非严格结构检查均退出 0。原始运行未丢弃数据。除最初假设外，配对重采样为探索性分析。一次单线程低优先级本机 CPU 重放，完全沿用历史 GPU 时间，无额外 GPU 占用。
- F001–F003 为模拟推导。主组交叉在 QD 320–336、66–68 GB/s。严格召回的 40 列表交叉在 384–400、76–80 GB/s。参见 [图](figures/sweep-001.png)、[所有对照](analysis/sweep-001-crossings.csv)和[条件配对区间](analysis/sweep-001-paired.csv)。
- 独立审阅后由项目协调者执行严格检查。重放新 ID 命令见 [README](README.md)。

```bash
python3 /home/kexin/DAC-2027/System/shared/research-project-manager/scripts/research.py run . E001 sweep-001
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B experiments/E001_media-crossover/code/execute.py sweep-001
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B experiments/E001_media-crossover/code/analyze.py sweep-001
python3 /home/kexin/DAC-2027/System/shared/research-project-manager/scripts/research.py validate . --experiment E001
```

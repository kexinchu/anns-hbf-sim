# T134 单独构建和集成测试

2026-12-23 至 24 UTC，GNU C++ 13.3.0，Python 3.12.3，默认索引、关闭 CUDA 和快速示例。第一次配置没有将项目自带的 CMake 放入 PATH，[记录](configure.txt)保留。换用库内工具后，[配置](configure2.txt)、[编译](build.txt)和 [144 项 CPU 测试](ctest.txt)全部通过。首轮复现的 `hbf_detailed_read` 与 T132 用于采集的归档二进制 SHA-256 均为 `0ad9cc87f50207a5a970bd024c006cba031f90d747551cae3b28a05ba39c04a4`。仅作功能验证，宿主耗时不参与模拟吞吐。

从仓库根目录选择空的构建目录复核。

```bash
export PATH="$PWD/.venv/bin:$PATH"
d=build-e037-recheck
cmake -S . -B "$d" -DCMAKE_BUILD_TYPE=Release -DANNS_CUDA_VALIDATION=OFF -DANNS_BUILD_EXAMPLES=OFF -DBUILD_TESTING=ON
cmake --build "$d" --parallel 1
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ctest --test-dir "$d" --output-on-failure --parallel 1
sha256sum "$d/hbf_detailed_read" experiments/E037_hbf-sg3-validation/results/cold32-001/raw/hbf_detailed_read
```

[离线复核包检查](offline.txt)使用全新临时目录，和本地原始结果隔离。执行 `python3 -B -S experiments/E037_hbf-sg3-validation/coordinator/test_kit.py` 验证压缩包、147 个文件和图表。仅在临时副本中增加一页汇总字节，先保留原指纹，再更新该条指纹。两次均须拒绝。测试通过后删除临时副本，不改原始运行。

离线包 SHA-256 为 `fb095b0abbae4f4ec00ae5e520ae0101cda7f9a79f47825e12acd664ebde94d8`。从仓库根目录执行 `python3 -B -S experiments/E037_hbf-sg3-validation/coordinator/kit.py /tmp/e037-rebuild.zip` 可重建。目标文件须尚不存在。

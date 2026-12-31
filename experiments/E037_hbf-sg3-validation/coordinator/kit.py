"""Make a deterministic, portable, data-only evidence subset plus a Python reader."""
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import sys
from pathlib import Path
import json
import hashlib
from check import HERE, GROUPS, audit, raw

EXPERIMENT = HERE.parent
INFO = """# E037 单栈冷页带宽离线复核

在解压出的 E037 目录运行下列命令，仅需 Python 3.10 或更新版本的标准库。

```bash
python3 -B -S coordinator/check.py
```

输出应与 coordinator/headline.json 逐字一致。用 SHA256SUMS 核对传输完整性。
核验输入和原始输出 SHA-256、冷热与唯一页数量、命令及核心忙时、速率和容量、
整窗、差分、过线条件、四个 tR、三个降配、同 bank 门控、8+9 个公开点。
结果均来自正常读模拟。1 B/ps 等于十进制 1 TB/s。论文对照用增量速率。
188 档 37,675/37,676 页是单模块乘 16 的对称推演。128/160 MiB 为整栈实跑。

这是原始证据的子集，各 run.json 和预登记文件中的外部路径指向完整仓库。
不含模拟器、二进制、全部源码、FlashLab 补充实验、审查员的额外检查或全部短例。
大窗原生输出为配置和汇总，未归档逐拍明细。离线复算不能代替完整的事件审查或硬件验证。

[Zhang 等的模拟对照](https://arxiv.org/pdf/2612.04793v2#page=5)
[Li 等的公开介质数据](https://github.com/jager197/accel-sim-hbf/tree/4aa3cf469a154e4fe7ba02737a98d58eb419081a/artifact/reference)
[OCP HBF v0.7.0](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/)
"""


def main(target):
    assert __debug__
    payload = {'README.md': INFO.encode()}
    assert (HERE/'headline.json').read_text() == json.dumps(audit(),indent=2)+'\n'
    def include(p):
        assert p.is_file() and not p.is_symlink()
        payload[str(p.relative_to(EXPERIMENT))] = p.read_bytes()
    for name in ['check.py', 'headline.json', 'figure.py', 'comparison.svg', 'design.md',
                 'slow.md','full188.md','public/manifest.json','public/media_saturation.csv',
                 'public/external_summary.csv']:
        include(HERE/name)
    for group in GROUPS + ['slow','full188']:
        p = raw(group)
        include(p.parent/'run.json')
        for file in sorted(p.iterdir()):
            if file.is_file() and file.name.endswith(('.jsonl', '.json', '.gz')):
                include(file)
    hashes = [f'{hashlib.sha256(b).hexdigest()}  {n}\n' for n,b in sorted(payload.items())]
    payload['SHA256SUMS'] = ''.join(hashes).encode()
    with ZipFile(target, 'x', compression=ZIP_DEFLATED) as z:
        for n,b in sorted(payload.items()):
            info=ZipInfo('E037/'+n,(2026,12,24,0,0,0))
            info.external_attr=0o100644<<16
            z.writestr(info,b,compress_type=ZIP_DEFLATED,compresslevel=9)
    print(len(payload),target.stat().st_size,hashlib.sha256(target.read_bytes()).hexdigest())


if __name__=='__main__':
    main(Path(sys.argv[1]))

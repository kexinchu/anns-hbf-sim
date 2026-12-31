"""Update this experiment's local evidence manifest after independent validation."""
from record import *
import csv
def read(name):
    with (E/'analysis/main'/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def bymethod(name):return {r['method']:r for r in read(name)}
def label(r):return f"{r['method']} B{r['B']}/W{r['W']} {float(r['qps']):,.0f} QPS"
best=bymethod('best');sp=best['spann'];a=bymethod('b4w1')['spann'];x=bymethod('b64w2')['spann']
check=E/'verification/run.log';review=E/'verification/review.md'
assert check.is_file() and review.is_file() and 'PASS' in review.read_text()
runs=[json.loads(f.read_text()) for f in E.glob('results/*/run.json')]
assert all(r['status'] in ('completed','failed') for r in runs)
assert next(iter(best))=='bang' and float(sp['any_pct'])-float(a['any_pct'])>10
def paths(glob):return sorted(rel(f) for f in E.glob(glob) if f.is_file() and f.stat().st_size>0)
def ev(num,claim,scope,files):
    return dict(id=f'F{num}',kind='derived',claim=claim,scope=scope,paths=[rel(E/f) for f in files]+[rel(review)])
evidence=[ev(372,f"{len(read('grid'))} 个配置的平均 10 ms 内最优点为 "+'，'.join(label(r) for r in best.values())+'。','H200 级 GPU，SG3 只读，7 GiB，1,024 条冻结查询，Recall@10 95%–95.3%。',['analysis/main/best.csv','analysis/main/grid.csv','analysis/main/coverage.csv','analysis/main/unconstrained.csv','analysis/main/tails.csv']),
 ev(373,f"原 SPANN 的 B4/W1 和最优点实际响应发送时间分别占 {float(a['any_pct']):.2f}% 和 {float(sp['any_pct']):.2f}%。同 B64/W2 的原始 SPANN {float(x['qps']):,.0f} QPS，强基线 38,955 QPS。",'通道回传区间并集与批内不同评分 ID 统计。强基线原有双槽单列。',['analysis/main/delivery.csv','analysis/main/b64w2.csv','analysis/main/strong.csv','results/anchor-001/raw/console.log']),
 ev(374,'BANG 的 B448/W1 三次均值达标，按完整批均值有一遍超过 10 ms。RUMMY 的单查询向量负载使有效带宽与吞吐排序不同。','只代表固定查询上的成本投影。供数占比和检索工作量分别统计。',['results/graph-sensitivity-001/raw/runs.csv','analysis/main/paired.csv','analysis/main/profile_crosscheck.csv','analysis/main/latency_budget.csv','results/cross-001/raw/console.log','verification/run.log'])]
m=json.loads((E/'experiment.json').read_text())
m.update(status='completed',outcome='rejected',hypothesis='H066 原始 SPANN 吞吐最高。H067 调整并发后其实际供数时间相对 B4/W1 变化不超过十个百分点。',
    code_paths=paths('code/*')+paths('verification/*.py'),config_paths=paths('configs/*'),analysis_paths=paths('analysis/**/*')+paths('figures/*')+[rel(check),rel(review)],
    evidence=evidence,verification=dict(status='pass',independent=True,report=rel(review)))
(E/'experiment.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n')
print(len(runs),'runs',len(m['code_paths']),'code',len(m['analysis_paths']),'analyses')

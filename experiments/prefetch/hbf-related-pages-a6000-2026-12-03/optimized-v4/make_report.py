from pathlib import Path
import json
P=Path(__file__).resolve().parent
S=json.loads((P/'summary.json').read_text());Sel=json.loads((P/'selected.json').read_text());A=json.loads((P/'audit.json').read_text());pairs=json.loads((P/'pairs.json').read_text())
def get(c):return next(x for x in S if x['config']==list(c) and x['split']=='test')
names={0:'原单CTA',1:'8分片',2:'8分片+条件图终止',3:'8分片+终止轻量返回'}
families={'wide':'宽展开','related':'关联页扩展','wide_overlap':'宽展开+预取重叠','related_overlap':'关联页+预取重叠'}
old0=get((0,1,0));opt0=get((0,1,3));wide0=get((0,0,0))
lead=f"8分片加终止轮轻量返回将关联路径GPU延迟从{old0['gpu_ms']:.3f}ms降至{opt0['gpu_ms']:.3f}ms，改善{100*(1-opt0['gpu_ms']/old0['gpu_ms']):.2f}%。相对同批宽展开仍慢{opt0['gpu_ms']-wide0['gpu_ms']:.3f}ms。条件图的每轮成本抵消了终止轮省下的工作，因此保留其负结果，采用更轻的返回版本。"
lines=['# 保持选页规则的优化：无插桩GPU测量与HBF模拟','',lead,'', '## 实现与语义', '', '固定10M/200D FP32、图度64、4KiB页3条记录、beam128/width64、关联页centroid规则每轮最多16页。8个CTA各取top256，再从2048候选中精确取top256；随后仍按256个centroid的查询距离取16页。没有改变选页目标、候选规则、页布局、入口或浮点精度。', '', '比较两种终止优化：GPU条件图在prepare发现终止后不执行后续body；轻量返回版本在选页kernel内全CTA一致检测done后立即返回。后者避免无用选择/评分计算，但仍付出空kernel启动成本。条件图本身的执行成本也计入测量，不能先验视为免费。', '', '宽展开同样得到终止优化和tile512/1024流水选项。流水是同一搜索轮内，两tile buffer、两个CUDA stream的页搬运与计算重叠；下一轮地址依赖仍被保留，不是跨轮oracle预取。', '', '## GPU整体延迟：实测', '', 'A6000 GPU1、batch=1。每配置预热，9次交错重复，报告每查询9次wall中位数再对64条test查询求平均。wall含初始化、host控制/同步、Graph launch与最终答案返回，不含索引与Graph构建；计时路径没有阶段计时event或trace读回。流水所需的禁用计时依赖event仍保留。', '', '|固定配置，整轮读取|GPU ms/query|相对原关联实现|', '|---|---:|---:|']
old=get((0,1,0))
for v in range(4):
 x=get((0,1,v));lines.append(f"|{names[v]}|{x['gpu_ms']:.6f}|{(x['gpu_ms']/old['gpu_ms']-1)*100:+.2f}%|")
lines+=['','以下各family只用32条tune查询选择实现与tile，报告64条test结果；重叠family允许tile512/1024，无重叠固定tile0。','', '|路径|所选(tile, related, version)|GPU实测 ms/query|test recall@10|','|---|---|---:|---:|']
for x in Sel:
 if x['metric']=='gpu_ms':
  t=x['test'];lines.append(f"|{families[x['family']]}|{t['config']}|{t['gpu_ms']:.6f}|{t['recall']:.6f}|")
lines+=['','## HBF整体延迟：条件模拟，非实测','','模型保留实测host/control开销，用HBF读取+计算流水替换resident搬运+计算流水。输入来自另外3次profile，每个对应wave/tile阶段取中位；这3次profile的wall不用于GPU实测表。最早resident流水从无插桩wall扣除后，所有残差必须非负。','', 'HBF假设：4KiB请求、20μs服务延迟、3TB/s链路；default为QD256/512banks，high_parallel为QD16384/32768banks，bank=pageID%banks。default的QD窗口本身将可达带宽限制在约52.4GB/s，不能把链路峰值当作已实现带宽。事件模型计入全局QD、bank排队、链路争用、两buffer限制及计算依赖。','', '**这些硬件参数和bank映射尚未经过物理HBF校准。GPU使用GDDR6的resident功能后端，不是A6000带有HBM/HBF。** 阶段插桩、缓存状态和代表性页到达顺序也是模型误差来源；重复采样通过一致性检查，不等于物理校准。','']
for metric in ['default_ms','high_parallel_ms']:
 lines += [f'### {metric}：tune选择，test报告','','|路径|所选配置|模拟 ms/query|GPU实测 ms/query|','|---|---|---:|---:|']
 for x in Sel:
  if x['metric']==metric:
   t=x['test'];lines.append(f"|{families[x['family']]}|{t['config']}|{t[metric]:.6f}|{t['gpu_ms']:.6f}|")
 lines.append('')
lines+=['## 同配置剩余差距','','下表固定整轮读取，关联为8分片+轻量终止，宽展开为原版。不是把不同场景下各自最佳配置拼成一次测量。','','|指标|宽展开|优化关联页|差值（关联−宽展开）|','|---|---:|---:|---:|']
b=get((0,0,0));r=get((0,1,3))
for label,m in [('GPU实测ms','gpu_ms'),('HBF default模拟ms','default_ms'),('HBF high_parallel模拟ms','high_parallel_ms'),('读取轮次','rounds'),('读取页数','pages')]:lines.append(f"|{label}|{b[m]:.6f}|{r[m]:.6f}|{r[m]-b[m]:+.6f}|")
lines+=['','这些实现优化没有改变搜索轨迹，因此关联规则省下的读取轮次和页数没有增加。不能把微基准中的局部选择加速线性乘以轮数，作为整体收益；也不能把这次没有获胜理解成关联页方向被排除。仍需区分未消除的选页成本、路径收益小，以及流水的分块/同步成本。','', '## 正确性与证据边界','',f"- {A['timed_queries']}次无插桩查询、{A['profile_queries']}次独立profile；{A['repeated_outputs_checked']}次重复答案、recall、轮次、页数一致。",'- 不同实现版本与tile的逐轮页集合、demand数量和最终IDs一致；wide与related在96条查询上逐查询top10 IDs也相同。64条test的recall@10均0.990625。',f"- HBF原生事件引擎与独立Python参考在{A['model_differential_cases']}个本次实际wave/参数组合上差分一致；最小resident残差{A['min_residual_ms']:.6f}ms，没有截零。",f"- GPU guard发现外来GPU1进程的样本数：{A['foreign_gpu_samples']}。",'- 本轮用于固定语义的实现比较；重复使用这些查询不构成新选页算法泛化收益证据。候选算法仍是此前的CAGRA-inspired分页实现，不能称为官方CAGRA端到端性能。','', '## 配对差值置信区间','', '单位ms，95%区间按64条查询配对中位延迟进行bootstrap；反映本查询集的差异，不覆盖未校准HBF硬件参数的不确定性。','','|A→B，tile0|指标|B−A|95%区间|','|---|---|---:|---|']
for p in pairs:
 if p['a'][0]==0 and p['metric']=='gpu_ms':lines.append(f"|{p['a']}→{p['b']}|GPU实测|{p['b_minus_a_ms']:+.6f}|{p['ci95']}|")
lines+=['','## 全部固定配置','','|tile|related|version|GPU实测ms|HBF default ms|HBF high_parallel ms|','|---:|---:|---:|---:|---:|---:|']
for x in S:
 if x['split']=='test':lines.append('|'+ '|'.join(map(str,x['config']))+f"|{x['gpu_ms']:.6f}|{x['default_ms']:.6f}|{x['high_parallel_ms']:.6f}|")
lines+=['','## 工件与失败记录','','`run.cu`/`kernels.cuh`保存全部实现，`report.py`保存验证与模型入口，`summary.json`/`selected.json`/`pairs.json`/`per_query.json`保存完整数值。原始runs/traces、第一轮记录和日志在`raw_artifacts.tar.gz`，remote_manifest记录源文件及原始日志hash。','', '第一轮15配置的profile在单个tune点出现−2.948μs残差，模型分析按协议失败；原始GPU实测仍有效，未将该残差截零或删除。后续统一采用3次独立profile中位数。第二次构建因服务器根盘写满在链接失败，随后将可执行文件也改存/dev/shm并完成构建；未删除其他任务数据。']
(P/'RESULTS.md').write_text('\n'.join(lines)+'\n')

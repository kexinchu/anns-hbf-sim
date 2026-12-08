import socket,json,csv,ast,hashlib
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
import numpy as np
P=Path(__file__).resolve().parent;D=P.parent/'hbf-outofcore-2026-11-20';O=P/'results';O.mkdir(exist_ok=True)
scope={}
tree=ast.parse((D/'analyze_integrated.py').read_text())
exec(compile(ast.Module(body=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in ('pipeline','producer_overlap')],type_ignores=[]),'pipeline-model','exec'),scope)
pipeline=scope['pipeline'];overlap=scope['producer_overlap']
m=json.load(open(P/'integrated/manifest.json'));assert m['complete'] and len(m['rows'])==254
native=json.load(open(P/'native_all.json'));compiled=json.load(open(P/'compiled_all.json'));group=json.load(open(P/'group_all.json'));assert all(x['complete'] for x in (native,compiled,group))
assert sum(g['exact_set_rows'] for r in native['rows'] for g in r['groups'])==7*4096
assert all(g['exact_candidate_sets'] for r in compiled['rows'] for g in r['groups'])
ref=np.load(D/'reference_keys.npy');gt=np.load(D/'groundtruth.npy');recall=float(np.mean([len(set((r&np.uint64(0xffffffff)).tolist())&set(g.tolist()))/10 for r,g in zip(ref,gt)]))
rows=[];checks=0;peak=0
for name in m['rows']:
 r=json.load(open(P/'integrated'/name));old=json.load(open(D/'integrated_strong'/name));cold=sum(c['cold_pages'] for u in r['units'] for c in u['chunks']);assert cold==sum(c['cold_pages'] for u in old['units'] for c in u['chunks'])
 assert r['raw_budget_bytes']==8*1024**3;peak=max(peak,r['sampled_device_bytes']);assert peak<32*1024**3
 for variant in ('separate','fused'):
  ans=np.load(D/f"answer_cpp_r{r['rep']}_page_{variant}_B{r['B']}_{r['start']}.npy");assert np.array_equal(ans,ref[r['start']:r['start']+r['B']]);checks+=r['B']
 p=r['producer'];pg=p['groups'];chunks=[c for u in r['units'] for c in u['chunks']];s=r['selection']['fused']
 x=dict(B=r['B'],rep=r['rep'],start=r['start'],route_ms=p['route_ms'],prepare_ms=sum(g['prepare_ms'] for g in pg),candidate_gpu_ms=sum(g['gpu_ms'] for g in pg),candidate_wall_ms=sum(g['wall_ms'] for g in pg),lut_ms=sum(g['setup_ms'] for g in pg),adc_ms=sum(g['adc_ms'] for g in pg),select_R_ms=sum(g['cuvs_ms'] for g in pg),ties_output_ms=sum(g['stable_ties_ms'] for g in pg),group_ms=sum(u['group_ms'] for u in r['units']),group_wall_ms=sum(u['group_wall_ms'] for u in r['units']),admit_ms=sum(c['admit_ms'] for c in chunks),gather_ms=sum(c['gather_ms'] for c in chunks),distance_ms=sum(c['distance_ms'] for c in chunks),fused_ms=sum(c['fused_ms'] for c in chunks),topk_ms=s['topk_ms'],cold_pages=cold,hbf_ms=cold*4096/3e9,model_serial_ms=pipeline(r,overlap=False),model_overlap_ms=overlap(r),model_zero_io_ms=overlap(r,bw=float('inf')),old_candidate_gpu_ms=sum(g['gpu_ms'] for g in old['producer']['groups']),old_group_ms=sum(u['group_ms'] for u in old['units']),old_model_ms=overlap(old))
 x['io_removal_pct']=100*(1-x['model_zero_io_ms']/x['model_overlap_ms']);x['improvement_pct']=100*(1-x['model_overlap_ms']/x['old_model_ms']);rows.append(x)
summary=[]
for B in (64,128,256,512,1024,2048,4096):
 rr=[x for x in rows if x['B']==B];assert len(rr)==2*4096//B
 d=dict(B=B,samples=len(rr),**{k:float(np.mean([x[k] for x in rr])) for k in rr[0] if k not in ('B','rep','start')});summary.append(d)
 for label,dat in [('native',native),('compiled',compiled)]:
  br=[x for x in dat['rows'] if x['B']==B]
  for k in br[0]['groups'][0]['times'][0]:d[label+'_'+k]=float(np.mean([sum(np.median([t[k] for t in g['times'][1:]]) for g in x['groups']) for x in br]))
 gr=[x for x in group['rows'] if x['B']==B]
 for label in ('reference','native'):d['group_isolated_'+label+'_ms']=float(np.mean([np.median([t['gpu_ms'] for t in x[label][1:]]) for x in gr]))
def savecsv(name,rs):
 with (O/name).open('w') as f:w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
savecsv('summary.csv',summary);savecsv('batch_metrics.csv',rows)
audit=dict(complete=True,queries=4096,batches=len(rows),answer_checks=checks,recall_at_10=recall,raw_bytes=8*1024**3,max_sampled_device_bytes=peak,all_cold_counts_equal_previous=True,all_candidate_sets_equal=True,scope='Actual A6000 components and GPU cache trace; HBF physical service and overlapping endpoint are modeled. Native official core uses a fixed-MIQ-route adapter, not the public complete-index search API.')
(O/'verification.json').write_text(json.dumps(audit,indent=2));(O/'summary.json').write_text(json.dumps(summary,indent=2))
hashes={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in P.iterdir() if x.suffix in ('.py','.cu','.so')};(O/'source_hashes.json').write_text(json.dumps(hashes,indent=2))
lines=['# A6000 原生 cuVS 与无 Python 热路径审计','',f'4096 查询；每种 B 完整消费全部查询。固定 BIGANN1B、MIQ 2×1024、nprobe317、PQ8×8、R20000。原向量区域 7 GiB cache＋两块 512 MiB staging，合计8 GiB。Recall@10={recall:.9f}。两轮集成、254个batch记录；{checks:,}个保存 query-results 独立核验通过。','',
'## 原生比较的确切范围','',
'官方 cuVS v26.02.00 的已编译 compute_similarity_select/run＋官方 select_k，经固定 MIQ 路由适配器调用。码本、PQ编码、探测列表不变；仅转换为官方交错布局。该布局实际占约15.157 GiB，而原紧凑PQ约7.451 GiB；两者的原向量预算都保持8 GiB。原生路径没有使用自写 ADC。此对照是原生搜索核心，不是重新训练索引或直接运行公共完整搜索入口。','',
'原生 FP32 舍入和任意并列策略会改变少量边界候选。为严格复用原候选及冷页轨迹，增加边界重算＋64位选择校正，全部28672个 query-config 候选集合验证通过。校正成本单列；无校正核心仅作为阶段成本对照，未独立实测其完整 rerank 召回，不能把它称为已合格的同召回端到端配置。','',
'## 候选生成：毫秒/batch，独立微基准','',
'|B|官方ADC/LUT|官方选择|额外严格校正|同算法C++ LUT|同算法C++ ADC|cuVS选择|精确并列处理|C++调用wall|',
'|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for x in summary:lines.append('|'+str(x['B'])+'|'+'|'.join(f'{x[k]:.3f}' for k in ['native_adc_ms','native_select_ms','native_canonical_ms','compiled_lut_ms','compiled_adc_ms','compiled_select_ms','compiled_ties_ms','compiled_wall_ms'])+'|')
lines+=['','C++保留旧标量FP32 LUT和共享LUT ADC，以sm86、--fmad=false编译；一次C++调用完成官方选择、阈值归约、并列收集、CUB实际段长排序、输出修正。无Python在这些热阶段之间发射或检查阈值；输入准备单列。工作区复用。最大实测并列数4120，原4096容量会进入回退路径；最终65536容量带计数审计，但只排序实际有效段。','',
'## 页分组：匹配输入与LRU的成对测量','',
'|B|旧CuPy分组|C++/CUB分组|集成后的完整分组及消费元数据|','|---:|---:|---:|---:|']
for x in summary:lines.append(f"|{x['B']}|{x['group_isolated_reference_ms']:.3f}|{x['group_isolated_native_ms']:.3f}|{x['group_ms']:.3f}|")
lines+=['','两者排序键、唯一页和完整LRU顺序逐批哈希一致；实际缓存准入后继续下一批。C++路径融合地址/键生成，使用CUB压缩、排序和唯一页提取、LRU更新。集成额外包含消费者地址输出、页片段边界和窗口元数据；它仍有少量Python外层控制，全部计入阶段时长。孤立分组测试保留原生索引大小的GPU占位，但不执行ADC；集成实际加载紧凑完整PQ索引。','',
'## 完整链路阶段实测＋3 TB/s模型','',
'|B|候选GPU实测|分组实测|融合gather/距离实测|top10实测|新增冷页|HBF模型ms|新重叠模型ms|旧重叠模型ms|','|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for x in summary:lines.append(f"|{x['B']}|{x['candidate_gpu_ms']:.3f}|{x['group_ms']:.3f}|{x['fused_ms']:.3f}|{x['topk_ms']:.3f}|{x['cold_pages']:.0f}|{x['hbf_ms']:.3f}|{x['model_overlap_ms']:.3f}|{x['old_model_ms']:.3f}|")
lines+=['','模型沿用两缓冲、有限缓存保护、实际冷页、候选依赖与填充/排空；整batch页聚合等待候选齐备。读取=冷页×4096/3e12秒。CPU路由、准备、候选wall包络、完整分组、准入和最终选择均计入，禁止直接对总GPU和总I/O取max。','',
'## 限制与结论','',
'- 阶段耗时、缓存目录、冷页数、正确性是远程实测；HBF服务及重叠端到端是模型。数据页消费字节仍由离线重建供给，不是物理HBF读。',
'- 模型没有校准 bank/sense、A6000入站、HBF写入与GPU访存竞争；未完整捕捉所有外层临时分配/控制。阶段GPU event不等于纯SM算术忙碌。',
'- 原生cuVS同路由适配和官方选择已比较，但没有证明所有版本/参数/码本精度的全局最优。原生任意边界策略仍缺独立完整召回核验；未用未合格结果替代最终同候选配置。',
'- 优化和验证使用同一固定查询集，说明实现成本，不构成学习策略独立测试泛化证据。',
f"- B4096的全链路阶段模型由 {summary[-1]['old_model_ms']:.3f} ms 降到 {summary[-1]['model_overlap_ms']:.3f} ms；页数完全不变。所有batch进一步消除HBF读取的最大模型收益 {max(x['io_removal_pct'] for x in summary):.3f}%。实现改进收益是真实阶段计时支持的；完整 retrieval 的计算/I/O瓶颈切换仍未在该3 TB/s配置下出现。不能将此解释为GPU算术峰值已饱和。",'',
'远程工件目录：`/home/kec23008/hbf-native-audit-2026-11-23/`。原生、同算法C++、成对分组和集成分别保存于 native_all.json、compiled_all.json、group_all.json、integrated/。失败预检和日志保留；首个过滤器类型错误导致ADC未执行的结果已标为invalid，不参与任何统计。']
(O/'REPORT.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(audit));print(json.dumps([{k:x[k] for k in ('B','candidate_gpu_ms','group_ms','hbf_ms','model_overlap_ms','io_removal_pct','improvement_pct')} for x in summary]))

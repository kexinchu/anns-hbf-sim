from pathlib import Path
import csv,json,statistics as st,math
p=Path('/home/kec23008/hbf-gemm-layout-2026-11-20')
def summarize(rows):
 base={r['repeat']:r for r in rows if r['job']=='baseline'};out=[]
 for job in dict.fromkeys(r['job'] for r in rows):
  rr=[r for r in rows if r['job']==job];d=[base[r['repeat']]['wall_ms']-r['wall_ms'] for r in rr];se=st.stdev(d)/math.sqrt(len(d))
  out.append(dict(job=job,wall_ms=st.mean(r['wall_ms'] for r in rr),gemm_ms=st.mean(r['stages_ms']['gemm'] for r in rr),topk_ms=st.mean(r['stages_ms']['local_top10'] for r in rr),saving_ms=st.mean(d),saving95ci=[st.mean(d)-2.201*se,st.mean(d)+2.201*se]))
  assert all(r['recall']==rr[0]['recall'] and r['set_agreement']==1.0 and r['gpu_live_bytes']==13476601856 for r in rr)
 return out
series={
 'layout':summarize(json.loads((p/'final_results.json').read_text())['rows']),
 'address':summarize(json.loads((p/'static_results.json').read_text())),
 'prefetch':summarize(json.loads((p/'prefetch_results.json').read_text()))}
(p/'paired_summary.json').write_text(json.dumps(series,indent=2))
metrics={}
for n in ['baseline','compact','padded','transpose','prefetch']:
 r=list(csv.DictReader((p/(n+'_raw.csv')).open()))[-1]
 shared=p/(n+'_shared_raw.csv')
 if shared.exists():r.update(list(csv.DictReader(shared.open()))[-1])
 keys=['smsp__inst_executed.sum','smsp__issue_active.avg.pct_of_peak_sustained_active','sm__warps_active.avg.pct_of_peak_sustained_active','sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_elapsed','launch__registers_per_thread','smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio','smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio','smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio','smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio','smsp__sass_inst_executed_op_shared_ld.sum','smsp__sass_inst_executed_op_shared_st.sum','l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum','smsp__sass_thread_inst_executed_op_ffma_pred_on.sum']
 metrics[n]={k:float(r[k]) for k in keys if r.get(k)}
 metrics[n]['non_ffma_warp_inst']=metrics[n]['smsp__inst_executed.sum']-9646848000
(p/'metrics_final.json').write_text(json.dumps(metrics,indent=2))
lines=['# A6000 B=2048：shared 布局、复制粒度与寄存器存活期联合消融','',
 '**结论：已找到保住原驻留能力且降低非 FMA 指令的版本，但没有端到端净收益，不替换已采用主循环。** t4/1 为127 registers/thread、无 spill，实测 occupancy 约33.25%；非 FFMA 指令减少约26.6%，总指令减少约7.9%。发射率却从80.0%降至64.1%，long-scoreboard/issue 从0.530增至1.466。其同步 staging 没有保持原 CUTLASS 全局加载软件流水线，说明少指令与同驻留数仍不足以保证净收益。',
 '紧凑异步 h8/4 虽保住驻留数，但 shared-load 指令变为约3.8倍，并引入12.06B load bank-conflict计数；联合改变粒度和padding的g8/4把该计数降至1.206B，仍未胜出。下一 tile L1 预取把 long-scoreboard/issue 降至1.231，但总指令增多且发射率进一步降至59.4%，端到端退步。以上只约束本轮具体实现，不证明所有异步或向量加载都不可行。',
 '',
 '所有编译、GPU 实验、统计均在 cloudsys02 物理 GPU 1（RTX A6000）执行。原 accepted.py、新精确 top-k、carveout50 保持不变。',
 '', '## 测量口径','',
 'Text2Image10M / IVF4096 / nprobe256 / D200 / B2048。固定原索引、查询和 FP32 累加顺序，关闭 TF32；32 GiB pool limit，所有正式运行 live GPU bytes=13,476,601,856。Recall@10=0.993798828125，参考 top10 集合一致率100%。',
 'Endpoint 从 CPU query 输入到 CPU top10 输出，包含路由、分组/打包、GEMM、精确选择、传输；GPU-resident，不包含 embedding、排队或 HBF 硬件读取。每组12轮正反交替配对，95%区间为固定 batch 重复测量的近似 t 区间，不代表跨数据集泛化。', '']
for group,rows in series.items():
 lines+=['## '+group,'','|方案|GEMM ms|local top-k ms|Endpoint ms|相对同组基线节省 ms|95% CI ms|','|---|---:|---:|---:|---:|---|']
 for r in rows:lines.append(f"|{r['job']}|{r['gemm_ms']:.3f}|{r['topk_ms']:.3f}|{r['wall_ms']:.3f}|{r['saving_ms']:.3f}|[{r['saving95ci'][0]:.3f}, {r['saving95ci'][1]:.3f}]|")
 lines+=['']
lines+=['## Profiler','', '|内核|regs/thread|occupancy %|issue slots %|非 FFMA warp 指令 B|long-scoreboard/issue|shared-load 指令 B|shared-load bank conflicts B|','|---|---:|---:|---:|---:|---:|---:|---:|']
for n,m in metrics.items():
 keys=['launch__registers_per_thread','sm__warps_active.avg.pct_of_peak_sustained_active','smsp__issue_active.avg.pct_of_peak_sustained_active','non_ffma_warp_inst','smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio','smsp__sass_inst_executed_op_shared_ld.sum','l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum']
 vals=[m.get(k) for k in keys]
 vals=[v/1e9 if i in [3,5,6] and v is not None else v for i,v in enumerate(vals)]
 lines.append('|'+n+'|'+'|'.join('—' if v is None else f'{v:.3f}' for v in vals)+'|')
lines+=['', '基线、compact、padded、transpose 额外直接 FFMA 计数均保存于 *_shared_raw.csv；相同 tile 工作为617.398 GFLOP，有用距离工作475.681 GFLOP。非 FFMA 计数按相同距离指令数从总 warp 指令中扣除。NCU replay 时长与普通端到端计时分开；warp stall/issue 不是 wall-time 百分比。',
 '', '## 实现对应关系','',
 '- baseline：上一轮采用的 CUTLASS cfg1，64×128 CTA / 32×64 warp tile。',
 '- compact：h8/4，16-byte cp.async，row-major shared stride8，复制地址/有效谓词提前计算并递增，全局复制与计算双缓冲；不双份预取 warp operand，116 regs，无 spill。',
 '- padded：g8/4，8-byte cp.async，shared stride10，保留相同 CTA、累加和全局布局，116 regs，无 spill。此对照同时改变复制粒度与 padding，是联合消融，不是纯 padding 因果归因。',
 '- transpose8/16：t2/1、t4/1，8/16-byte 全局读取到寄存器，再转置写入原 ColumnMajor A / RowMajor B shared 布局；沿用原 CUTLASS warp MMA 与寄存器 operand 预取。t4=127 regs，无 spill；t2 有20-byte spill stores/loads。',
 '- fixed_shared_address：t4static/1，同步版本固定 shared stage 地址，去掉不必要的地址切换。',
 '- prefetch_next：t4prefetch/1，在固定 shared 地址版上预取下一 K tile 到 L1；124 regs，无 spill，不新增持久 operand 数组。',
 '- 额外筛选：v/h stride8/12/16，各六种同步/异步与 operand 预取模式，g4/stride9 与 g8/stride10；screen_results.json 保留全部结果。stride12/16 的 shared 用量更高，不能仅凭128-register上限声称维持原驻留数。',
 '- 单独提高 DefaultGemm alignment 的 align2 编译失败：原 thread map 每 access 为1元素，不满足向量访问静态断言。保留失败日志，不当成已运行结果。',
 '', '## 正确性与复现','',
 '跨 tile 边界的 (M,N)=(1,1),(33,129),(65,257)，与原基线逐距离位级相等；每个已测试模式重复3次。转置实现仅验证/计时 mode0 的 variants0/1，不把其未使用的其他 dispatch 项视作受支持版本。正式查询每次验证 recall 和 top10 集合，主要对照的答案及所有运行的计时、质量记录已保存。',
 '使用 Nsight Compute 打开 baseline.ncu-rep、compact.ncu-rep、padded.ncu-rep、transpose.ncu-rep、prefetch.ncu-rep；shared 专项报告包含直接 bank-conflict、shared 指令和 FFMA 计数。',
 '远程复现：', '```sh','cd /home/kec23008/hbf-cutlass-2026-11-19','CUDA_VISIBLE_DEVICES=1 NVIDIA_TF32_OVERRIDE=0 OPENBLAS_NUM_THREADS=8 /home/kec23008/miniconda3/envs/gpu-anns/bin/python /home/kec23008/hbf-gemm-layout-2026-11-20/prefetch_run.py','```',
 '', 'Sanitizer 对 h8、g8 的6种模式，以及 t4prefetch 的2种同步模式运行 memcheck/racecheck；详情见 sanitizer_*.log。其他变体仅声称完成逐距离和真实查询验证。',
 '一次自动生成的预取计时脚本漏列预取版本，保留为 prefetch_*missing_variant*；它不用于预取收益判断。最终 prefetch_results.json 显式包含4种方案。',
 '结果应按各自配对组比较，不用前一轮绝对时间差作收益。不覆盖此前 accepted.py 或原动态库。']
(p/'README.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(series,indent=2))

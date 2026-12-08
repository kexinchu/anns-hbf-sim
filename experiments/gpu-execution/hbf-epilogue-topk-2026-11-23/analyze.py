from pathlib import Path
import json,statistics,math,sqlite3,re,subprocess,shutil,hashlib
P=Path(__file__).resolve().parent
rows=json.loads((P/'results.json').read_text());choice=json.loads((P/'chosen.json').read_text())['fused'];summary={}
for name in ['baseline','split128',choice]:
 rr=[r for r in rows if r['name']==name]
 summary[name]={k:statistics.mean(r[k] for r in rr) for k in ['wall_ms','gpu_live_bytes','score_bytes','local_top10_bytes','recall','agreement','tile_fma_flops','useful_flops']}
 summary[name]['std_ms']=statistics.stdev(r['wall_ms'] for r in rr)
 summary[name]['effective_TF']=summary[name]['useful_flops']/summary[name]['wall_ms']/1e9
 summary[name]['stages_ms']={k:statistics.mean(r['stages_ms'][k] for r in rr) for k in rr[0]['stages_ms']}
paired={}
for base in ['baseline','split128']:
 a={r['repeat']:r['wall_ms'] for r in rows if r['name']==base};b={r['repeat']:r['wall_ms'] for r in rows if r['name']==choice};v=[a[i]-b[i] for i in a];m=statistics.mean(v);h=2.201*statistics.stdev(v)/math.sqrt(len(v));paired[base]=dict(saved_ms=m,approx95_t_interval=[m-h,m+h])
control=json.loads((P/'recompile_control.json').read_text());cs={n:dict(wall_ms=statistics.mean(r['wall_ms'] for r in control if r['name']==n),gemm_ms=statistics.mean(r['stages_ms']['gemm'] for r in control if r['name']==n)) for n in ['baseline','recompiled']}
result=dict(chosen=choice,summary=summary,paired=paired,recompile_control=cs)
(P/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
c=sqlite3.connect(P/'fusion.sqlite');c.row_factory=sqlite3.Row;strings=dict(c.execute('select id,value from StringIds'));ranges=[]
for r in c.execute('select * from NVTX_EVENTS'):
 n=r['text'] or strings.get(r['textId'],'')
 if any(n.startswith(x+'_B2048_') for x in summary) and r['end']:ranges.append(dict(r,name=n))
events=[];profiles=[]
for r in ranges:
 ks=[dict(k) for k in c.execute('select * from CUPTI_ACTIVITY_KIND_KERNEL where start>=? and end<=?',(r['start'],r['end']))];totals={}
 for k in ks:
  n=strings[k['demangledName']]
  kind=('Fused' if r['name'].startswith(choice+'_') else 'GEMM') if 'cutlass_grouped' in n else 'top-k' if 'official_select' in n else 'Merge' if n=='merge' else 'other'
  totals[kind]=totals.get(kind,0)+(k['end']-k['start'])/1e6
  events.append(dict(name=n,ph='X',ts=k['start']/1000,dur=(k['end']-k['start'])/1000,pid=1,tid=k['streamId'],args=dict(endpoint=r['name'],kind=kind,grid=[k['gridX'],k['gridY'],k['gridZ']],block=[k['blockX'],k['blockY'],k['blockZ']])))
 events.append(dict(name=r['name'],ph='X',ts=r['start']/1000,dur=(r['end']-r['start'])/1000,pid=2,tid=0));profiles.append(dict(name=r['name'],wall_ms=(r['end']-r['start'])/1e6,kernel_totals_ms=totals))
(P/'trace.json').write_text(json.dumps(dict(traceEvents=events)));(P/'profile_summary.json').write_text(json.dumps(profiles,indent=2))
old=(P.parent/'hbf-list-pipeline-2026-11-20/pipeline_flamechart.html').read_text()
js=old[old.index('function el('):old.index('</script>')]
js=js.replace("k.args.kind==='GEMM'?'#2c8cba':k.args.kind==='top-k'?'#7c62b1':'#529e8a'", "k.args.kind==='GEMM'?'#2c8cba':k.args.kind==='Fused'?'#d77d32':k.args.kind==='top-k'?'#7c62b1':k.args.kind==='Merge'?'#b55172':'#529e8a'")
html='''<!doctype html><meta charset="utf-8"><title>Exact top-k epilogue: A6000 profile</title><style>body{font:16px system-ui;background:#f5f8fb;color:#1c3548;margin:30px}p{line-height:1.6;max-width:1150px}table{border-collapse:collapse;background:white}td,th{padding:10px;border-bottom:1px solid #ddd}svg{width:100%;background:white;border:1px solid #ccd6df}pre{white-space:pre-wrap;word-break:break-all;background:#e6eef5;padding:16px}select,button{font:inherit;padding:8px}h2{font-size:20px}</style><h1>精确局部 top-k epilogue 融合 · A6000 · B=2048</h1>
<p>全部实测在 cloudsys02 GPU 0。保持原 FP32 CUTLASS 主循环、64×128 tile、相同索引/候选/召回与 32 GiB 预算。baseline：完整分数 + 整 list 官方选择；split128：完整分数 + 每128候选官方选择；融合：shared-memory epilogue 内官方 warp 精确选择。</p>
<p><b>融合 kernel 包含距离和选择，不能把其全部耗时称作纯 GEMM 变慢。</b>细粒度局部 top-k 会增加中间候选与合并工作。表中正式延迟是无 profiler 的 12 轮均值；下方是独立捕获的 kernel 时间线。</p><div id="summary"></div><p id="verdict"></p>
<label>捕获轮次 <select id="run"><option value="1">第 2 轮</option><option value="0">第 1 轮</option></select></label><button id="reset">恢复全部区间</button><p>共同时间尺度。拖动区间缩放，点击 kernel 查看名称和配置。蓝色 GEMM，橙色融合距离+选择，紫色独立选择，红色最终合并。按 stream 分轨；这是 GPU flame timeline，不是 CPU 栈采样。</p><div id="charts"></div><pre id="detail">点击 kernel 查看详情</pre><h2>Profiler kernel 明细</h2><div id="profile"></div><p>NVTX 范围略宽于正式 wall 计时，包含末尾工作量统计，不包括正确性验证。NCU replay 的时钟与耗时不能替代正式端到端结果。没有 HBF 读取实测。</p><script>'''
init='const data='+json.dumps(result)+';const events='+json.dumps(events)+';const profiles='+json.dumps(profiles)+";const $=s=>document.getElementById(s);const ns='http://www.w3.org/2000/svg';let zoom=null;"
init+='''function table(target,heads,rows){let t=document.createElement('table');for(let row of [heads,...rows]){let tr=document.createElement('tr');for(let value of row){let td=document.createElement('td');td.textContent=value;tr.append(td)}t.append(tr)}$(target).append(t)}
table('summary',['路径','端点 ms','TFLOP/s','GEMM / 融合 ms','独立选择 ms','合并 ms','score GB','局部top10 GB'],Object.entries(data.summary).map(([n,r])=>[n,r.wall_ms.toFixed(3),r.effective_TF.toFixed(3),r.stages_ms.gemm.toFixed(3),(r.stages_ms.local_top10||0).toFixed(3),r.stages_ms.global_merge.toFixed(3),(r.score_bytes/1e9).toFixed(3),(r.local_top10_bytes/1e9).toFixed(3)]));
$('verdict').textContent='最佳融合选择器 '+data.chosen+'；相对最强完整串行节省 '+data.paired.baseline.saved_ms.toFixed(3)+' ms，相对同粒度分离控制节省 '+data.paired.split128.saved_ms.toFixed(3)+' ms。负值表示变慢。';
table('profile',['捕获','NVTX ms','kernel 类别累计 ms'],profiles.map(r=>[r.name,r.wall_ms.toFixed(3),JSON.stringify(r.kernel_totals_ms)]));
'''
html+=init+js+'</script>'
(P/'fusion_flamechart.html').write_text(html)
if shutil.which('node'):
 (P/'page_script.js').write_text(init+js);p=subprocess.run(['node','--check',str(P/'page_script.js')],capture_output=True,text=True);(P/'page_syntax_check.txt').write_text(str(p.returncode)+'\n'+p.stdout+p.stderr);assert p.returncode==0
print('PAGE_READY')

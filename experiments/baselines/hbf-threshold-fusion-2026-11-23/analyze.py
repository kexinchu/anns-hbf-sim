from pathlib import Path
import json,statistics as st,sqlite3,math,subprocess,hashlib
P=Path(__file__).resolve().parent
rows=json.loads((P/'results.json').read_text());summary={}
for name in ['baseline','old_fused','postfilter','threshold']:
 rr=[r for r in rows if r['name']==name];r=rr[0]
 summary[name]=dict(wall_ms=st.mean(x['wall_ms'] for x in rr),std_ms=st.stdev(x['wall_ms'] for x in rr),recall=r['recall'],agreement=min(x['agreement'] for x in rr),gpu_live_bytes=max(x['gpu_live_bytes'] for x in rr),stages_ms={k:st.mean(x['stages_ms'][k] for x in rr) for k in r['stages_ms']})
 summary[name]['effective_TF']=r['useful_flops']/summary[name]['wall_ms']/1e9
paired={}
for name in ['baseline','old_fused','postfilter']:
 a={r['repeat']:r['wall_ms'] for r in rows if r['name']==name};b={r['repeat']:r['wall_ms'] for r in rows if r['name']=='threshold'};v=[a[i]-b[i] for i in a];m=st.mean(v);h=2.201*st.stdev(v)/math.sqrt(len(v));paired[name]=dict(saved_ms=m,approx95_t_interval=[m-h,m+h],latency_reduction=m/st.mean(a.values()))
result=dict(summary=summary,paired=paired,chosen=json.loads((P/'chosen.json').read_text()),preflight=json.loads((P/'preflight.json').read_text()))
(P/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
c=sqlite3.connect(P/'threshold.sqlite');c.row_factory=sqlite3.Row;strings=dict(c.execute('select id,value from StringIds'));events=[];profiles=[]
for r in c.execute('select * from NVTX_EVENTS'):
 n=r['text'] or strings.get(r['textId'],'')
 if not any(n.startswith(x+'_B2048_') for x in summary) or not r['end']:continue
 totals={};gemms=0
 for k in c.execute('select * from CUPTI_ACTIVITY_KIND_KERNEL where start>=? and end<=? order by start',(r['start'],r['end'])):
  kn=strings[k['demangledName']];kind='other'
  if 'cutlass_filter' in kn:kind='Filtered GEMM'
  elif 'cutlass_grouped' in kn:
   kind='Seed GEMM' if n.startswith(('threshold','postfilter')) and gemms==0 else 'Old fused' if n.startswith('old_fused') else 'GEMM';gemms+=1
  elif 'official_select' in kn:kind='top-k'
  elif 'final_select' in kn:kind='Final compact top-k'
  elif 'filter_scores' in kn:kind='Post filter'
  elif kn=='merge':kind='Merge'
  totals[kind]=totals.get(kind,0)+(k['end']-k['start'])/1e6
  events.append(dict(name=kn,ph='X',ts=k['start']/1000,dur=(k['end']-k['start'])/1000,pid=1,tid=k['streamId'],args=dict(endpoint=n,kind=kind,grid=[k['gridX'],k['gridY'],k['gridZ']],block=[k['blockX'],k['blockY'],k['blockZ']])))
 events.append(dict(name=n,ph='X',ts=r['start']/1000,dur=(r['end']-r['start'])/1000,pid=2,tid=0));profiles.append(dict(name=n,wall_ms=(r['end']-r['start'])/1e6,kernel_totals_ms=totals))
(P/'trace.json').write_text(json.dumps(dict(traceEvents=events)));(P/'profile_summary.json').write_text(json.dumps(profiles,indent=2))
old=(P.parent/'hbf-list-pipeline-2026-11-20/pipeline_flamechart.html').read_text();js=old[old.index('function el('):old.index('</script>')]
js=js.replace("k.args.kind==='GEMM'?'#2c8cba':k.args.kind==='top-k'?'#7c62b1':'#529e8a'", "({'GEMM':'#2c8cba','Filtered GEMM':'#16945d','Seed GEMM':'#bb9b31','Old fused':'#d77d32','top-k':'#7c62b1','Post filter':'#ca5677'})[k.args.kind]||'#529e8a'")
html='''<!doctype html><meta charset="utf-8"><title>A6000 threshold fusion comparison</title><style>body{font:16px system-ui;margin:30px;background:#f5f8fb;color:#183348}p{max-width:1100px;line-height:1.6}table{border-collapse:collapse;background:white}td,th{padding:10px;border:1px solid #ddd}svg{width:100%;background:white}pre{white-space:pre-wrap;word-break:break-all}button,select{padding:8px}</style><h1>A6000 · B=2048 · 安全阈值融合</h1><p>同 Text2Image10M FP32 IVF4096、nprobe256、k10、候选集和32 GiB预算。新方法先从每个探测list的前32向量获得精确seed top10阈值；原GEMM重新计算所有候选，仅在epilogue写出达到阈值的分数和ID；最后精确top10。溢出回退完整基线并计入时间。</p><p>下表是无profiler的12轮交错测量；时间线是单独捕获。全部查询top10集合与冻结基线一致。单批结果与调参不构成独立测试集泛化证据；未实测HBF。GPU flame timeline并非CPU调用栈火焰图。</p><div id="summary"></div><h2>阶段均值（ms）</h2><pre id="stages"></pre><select id="run"><option value="1">捕获第2轮</option><option value="0">捕获第1轮</option></select><button id="reset">恢复视图</button><p>拖动缩放，点击kernel查看名称。四条路径使用共同时间尺度，按stream分轨。</p><div id="charts"></div><pre id="detail">点击kernel查看详情</pre><script>'''
init='const data='+json.dumps(result)+';const events='+json.dumps(events)+";const $=s=>document.getElementById(s);const ns='http://www.w3.org/2000/svg';let zoom=null;"
init+="let t=document.createElement('table');for(let row of [['路径','E2E ms','标准差 ms','有效TFLOP/s','Recall@10','答案一致'],...Object.entries(data.summary).map(([n,r])=>[n,r.wall_ms.toFixed(3),r.std_ms.toFixed(3),r.effective_TF.toFixed(3),r.recall,r.agreement])]){let tr=document.createElement('tr');for(let v of row){let td=document.createElement('td');td.textContent=v;tr.append(td)}t.append(tr)}$('summary').append(t);$('stages').textContent=JSON.stringify(Object.fromEntries(Object.entries(data.summary).map(([n,r])=>[n,r.stages_ms])),null,2);"
(P/'threshold_flamechart.html').write_text(html+init+js+'</script>');(P/'page_script.js').write_text(init+js)
p=subprocess.run(['node','--check',str(P/'page_script.js')],capture_output=True,text=True);(P/'page_syntax_check.txt').write_text(str(p.returncode)+'\n'+p.stdout+p.stderr);assert p.returncode==0
(P/'source_hashes.txt').write_text('\n'.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name for f in P.iterdir() if f.suffix in ('.py','.cu','.so')))

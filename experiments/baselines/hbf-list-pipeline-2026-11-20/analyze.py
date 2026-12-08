from pathlib import Path
import json,sqlite3,collections,math,statistics
P=Path(__file__).resolve().parent
rows=json.loads((P/'results.json').read_text());chosen=json.loads((P/'chosen.json').read_text())
for r in json.loads((P/'priority_results.json').read_text()):
 r['name']={'monolithic':'priority_monolithic','serial':'priority_serial','overlap_high':'overlap_high'}[r['name']];rows.append(r)
summary={}
for name in ['monolithic','serial','overlap','priority_monolithic','priority_serial','overlap_high']:
 rr=[r for r in rows if r['name']==name]
 summary[name]={k:statistics.mean([r[k] for r in rr]) for k in ['wall_ms','gpu_live_bytes','score_bytes','recall','agreement']}
 summary[name]['std_ms']=statistics.stdev(r['wall_ms'] for r in rr)
 summary[name]['stages_ms']={k:statistics.mean(r['stages_ms'][k] for r in rr) for k in rr[0]['stages_ms']}
 summary[name]['effective_TF']=rr[0]['useful_flops']/summary[name]['wall_ms']/1e9
 if 'monolithic' not in name:
  for k in ['gemm_sum_ms','select_sum_ms','event_overlap_ms']:summary[name][k]=statistics.mean(r[k] for r in rr)
paired={}
for base,variant in [('monolithic','overlap'),('serial','overlap'),('priority_monolithic','overlap_high'),('priority_serial','overlap_high')]:
 a={r['repeat']:r['wall_ms'] for r in rows if r['name']==base};b={r['repeat']:r['wall_ms'] for r in rows if r['name']==variant}
 d=[a[i]-b[i] for i in a];m=statistics.mean(d);ci=2.201*statistics.stdev(d)/math.sqrt(len(d))
 paired[base]=dict(saved_ms=m,approx95_t_interval=[m-ci,m+ci])
result=dict(chosen=chosen,summary=summary,paired=paired)
(P/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
c=sqlite3.connect(P/'pipeline.sqlite');c.row_factory=sqlite3.Row
strings=dict(c.execute('select id,value from StringIds'));ranges=[]
for r in c.execute('select * from NVTX_EVENTS'):
 n=r['text'] or strings.get(r['textId'],'')
 if any(n.startswith(x+'_B2048_') for x in ['monolithic','serial','overlap','priority_serial','overlap_high']) and r['end']:ranges.append(dict(r,name=n))
def intersection(aa,bb):return sum(max(0,min(a[1],b[1])-max(a[0],b[0])) for a in aa for b in bb)/1e6
trace=[];profiles=[]
for r in ranges:
 ks=[dict(k) for k in c.execute('select * from CUPTI_ACTIVITY_KIND_KERNEL where start>=? and end<=?',(r['start'],r['end']))]
 gs=[];ss=[]
 for k in ks:
  n=strings[k['demangledName']];kind='GEMM' if 'cutlass_grouped' in n else 'top-k' if 'official_select' in n else 'other'
  if kind=='GEMM':gs.append((k['start'],k['end']))
  if kind=='top-k':ss.append((k['start'],k['end']))
  trace.append(dict(name=n,ph='X',ts=k['start']/1000,dur=(k['end']-k['start'])/1000,pid=1,tid=k['streamId'],args=dict(endpoint=r['name'],kind=kind,grid=[k['gridX'],k['gridY'],k['gridZ']],block=[k['blockX'],k['blockY'],k['blockZ']])))
 trace.append(dict(name=r['name'],ph='X',ts=r['start']/1000,dur=(r['end']-r['start'])/1000,pid=2,tid=0))
 profiles.append(dict(name=r['name'],wall_ms=(r['end']-r['start'])/1e6,gemm_ms=sum(b-a for a,b in gs)/1e6,topk_ms=sum(b-a for a,b in ss)/1e6,actual_kernel_overlap_ms=intersection(gs,ss),gemm_count=len(gs),topk_count=len(ss)))
(P/'trace.json').write_text(json.dumps(dict(traceEvents=trace)));(P/'profile_summary.json').write_text(json.dumps(profiles,indent=2))
print('PROFILE',json.dumps(profiles,indent=2))
html='''<!doctype html><meta charset="utf-8"><title>List pipeline: measured profile</title><style>body{font:16px system-ui;background:#f5f8fb;color:#1c3548;margin:30px}p{line-height:1.6;max-width:1150px}table{border-collapse:collapse;background:white}td,th{padding:10px;border-bottom:1px solid #ddd}svg{width:100%;background:white;border:1px solid #ccd6df}pre{white-space:pre-wrap;word-break:break-all;background:#e6eef5;padding:16px}select,button{font:inherit;padding:8px}h2{font-size:20px}</style>
<h1>按 list 双缓冲流水 · A6000 · B=2048</h1><p>同索引、候选、FP32 内积、官方精确 top-k、32 GiB 预算。原 GEMM / 选择二进制未改变。真实 GPU 时间线按 CUDA stream 分轨，重叠不重复算成端点时间。表格来自 12 轮无 profiler 配对，时间线为独立 Nsight Systems 捕获。</p>
<div id="summary"></div><p id="verdict"></p>
<label>捕获轮次 <select id="run"><option value="1">第 2 轮</option><option value="0">第 1 轮</option></select></label>
<button id="reset">恢复全部区间</button><p>三条路径以各自起点对齐，共用时间尺度。拖动区间可放大，点击 kernel 查看原始名称与配置。蓝色 GEMM，紫色 top-k，绿色其他。均非 CPU 调用栈采样火焰图。</p><div id="charts"></div><pre id="detail">点击 kernel 查看详情</pre>
<h2>硬件 kernel 重叠与变慢</h2><div id="profile"></div>
<p>“实际重叠”来自 GPU kernel 区间交集，不等于净节省。GEMM / top-k 各自累计运行时间可能因并发争用变长。事件计时包含事件边界间的调度间隙，因此归因以这份 kernel 时间线为准。吞吐不含 batch 等待、embedding、建索引或 HBF 读取。</p>
<script>const data=__DATA__,events=__TRACE__,profiles=__PROFILES__;const $=s=>document.getElementById(s);const ns='http://www.w3.org/2000/svg';let zoom=null;
function table(target,heads,rows){let t=document.createElement('table');for(let row of [heads,...rows]){let tr=document.createElement('tr');for(let value of row){let td=document.createElement('td');td.textContent=value;tr.append(td)}t.append(tr)}$(target).append(t)}
table('summary',['模式','端点 ms','有效 TFLOP/s','分数缓冲 MB','Recall','答案集合一致'],Object.entries(data.summary).map(([n,r])=>[n,r.wall_ms.toFixed(3),r.effective_TF.toFixed(3),(r.score_bytes/1e6).toFixed(1),r.recall.toFixed(6),r.agreement]));
$('verdict').textContent='冻结配置 '+data.chosen.config+'；list 组数 '+data.chosen.groups+'。双缓冲相对原串行节省 '+data.paired.monolithic.saved_ms.toFixed(3)+' ms；相对同分组串行节省 '+data.paired.serial.saved_ms.toFixed(3)+' ms。负值表示变慢。';
table('profile',['捕获','端点 ms','GEMM 累计 ms','top-k 累计 ms','实际 kernel 重叠 ms'],profiles.map(r=>[r.name,...[r.wall_ms,r.gemm_ms,r.topk_ms,r.actual_kernel_overlap_ms].map(x=>x.toFixed(3))]));
function el(tag,a,text){let e=document.createElementNS(ns,tag);for(let [k,v]of Object.entries(a))e.setAttribute(k,v);if(text!==undefined)e.textContent=text;return e}
function render(){$('charts').replaceChildren();let es=events.filter(e=>e.pid===2&&e.name.endsWith('_'+$('run').value)),max=Math.max(...es.map(e=>e.dur));let [lo,hi]=zoom||[0,max];for(let ep of es){let ks=events.filter(e=>e.pid===1&&e.args.endpoint===ep.name),streams=[...new Set(ks.map(k=>k.tid))].sort((a,b)=>a-b),h=100+streams.length*45;let title=document.createElement('h2');title.textContent=ep.name+' · '+(ep.dur/1000).toFixed(3)+' ms';$('charts').append(title);let svg=el('svg',{viewBox:'0 0 1200 '+h});$('charts').append(svg);let x=t=>120+(t-lo)/(hi-lo)*1060;
for(let i=0;i<=5;i++){let t=lo+(hi-lo)*i/5;svg.append(el('line',{x1:x(t),x2:x(t),y1:25,y2:h-5,stroke:'#dbe3e8'}),el('text',{x:x(t),y:18,'font-size':12},(t/1000).toFixed(2)+' ms'))}
function block(ev,t,d,y,col,label){let a=Math.max(t,lo),b=Math.min(t+d,hi);if(b<=a)return;let w=x(b)-x(a),rect=el('rect',{x:x(a),y,width:w,height:30,fill:col});rect.append(el('title',{},ev.name+' '+(d/1000).toFixed(6)+' ms'));rect.onclick=()=>{$('detail').textContent=JSON.stringify({name:ev.name,start_ms:t/1000,duration_ms:d/1000,...ev.args},null,2)};svg.append(rect);if(w>90)svg.append(el('text',{x:x(a)+4,y:y+20,fill:'white','font-size':12,'pointer-events':'none'},label.slice(0,Math.floor(w/7))))}
svg.append(el('text',{x:5,y:60,'font-size':13},'端点'));block(ep,0,ep.dur,38,'#36556c',ep.name);
streams.forEach((st,i)=>{let y=83+i*45;svg.append(el('text',{x:5,y:y+20,'font-size':13},'stream '+st));for(let k of ks.filter(k=>k.tid===st))block(k,k.ts-ep.ts,k.dur,y,k.args.kind==='GEMM'?'#2c8cba':k.args.kind==='top-k'?'#7c62b1':'#529e8a',k.args.kind+' '+(k.dur/1000).toFixed(2))});let down=null;svg.onpointerdown=e=>down=e.clientX;svg.onpointerup=e=>{if(down===null||Math.abs(e.clientX-down)<8)return;let r=svg.getBoundingClientRect(),p=v=>Math.max(0,Math.min(1,((v-r.left)/r.width*1200-120)/1060)),a=p(Math.min(down,e.clientX)),b=p(Math.max(down,e.clientX));if(b>a){zoom=[lo+(hi-lo)*a,lo+(hi-lo)*b];render()}}}}
$('run').onchange=$('reset').onclick=()=>{zoom=null;render()};render();</script>'''
(P/'pipeline_flamechart.html').write_text(html.replace('__DATA__',json.dumps(result)).replace('__TRACE__',json.dumps(trace)).replace('__PROFILES__',json.dumps(profiles)))

from pathlib import Path
import ast,json
D=Path(__file__).resolve().parent;s=(D/'run.py').read_text();exec(compile(s.split('rows=[]')[0],str(D/'run.py'),'exec'))
for fn in ast.parse(s).body:
 if isinstance(fn,ast.FunctionDef):exec(compile(ast.Module(body=[fn],type_ignores=[]),'functions','exec'))
out=[]
for qi in [1879,1074,3345,905,3263]:
 tr=parse(D/f'q{qi}_local.trace');a0=saved['local']['answers'][qi];s0=saved['local']['stats'][qi];rows=[]
 for v,t in tr['scores'].items():
  if not(t['extra'] and t['admitted']):continue
  a,ss=run(qi,'local',skip=v);rows.append(dict(node=v,score_step=t['step'],expand_step=tr['expand'].get(v),same_answers=bool(np.array_equal(a,a0)),round_delta=float(ss[1]-s0[1]),page_delta=float(ss[0]-s0[0]),without_stats=ss.tolist()))
 valid=[r for r in rows if r['same_answers']]
 chosen=[min(valid,key=lambda r:(r['round_delta'],r['page_delta'])),max(valid,key=lambda r:(r['round_delta'],r['page_delta']))]
 for r in {r['node']:r for r in chosen}.values():run(qi,'local',D/f'q{qi}_local_skip{r["node"]}.trace',r['node'])
 out.append(dict(query=qi,interventions=rows));print(qi,'done',flush=True)
run(1879,'rule',D/'q1879_skip7178161.trace',7178161)
(D/'local_controls.json').write_text(json.dumps(out,indent=2))

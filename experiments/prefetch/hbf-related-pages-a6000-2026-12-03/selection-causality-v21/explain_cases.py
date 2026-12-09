import analyze_selection as a
import json,collections
D=json.loads((a.P/'analysis-b1-r0.json').read_text());g=next(g for g in D['gates'] if g['mode']==8 and g['query']==147 and g['wave']==5 and 1957724 in g['release']);v=g['views']['first'];page=1957724
parents=[dict(rank=rank+1,node=node) for rank,node in enumerate(v['parents']) if page in a.neigh([node])]
case=dict(query=147,rep=0,B=1,mode=8,wave=5,page=page,source=v['source'],known_supporting_parents=parents,first_snapshot_ps=v['time'],demand_time_ps=g['demand_time'],gate_time_ps=g['time'],current_size=v['current']['size'],pool_size=v['f64']['size'],free=v['free'],support_slate_rank=v['slates']['support'].index(page)+1,deficit=g['deficit'],support_blocked_hits=v['ranks']['support_64']['blocked_hits'],idle_us=g['idle_ps']/1e6)
(a.P/'EXAMPLE.json').write_text(json.dumps(case,indent=2));print(case)

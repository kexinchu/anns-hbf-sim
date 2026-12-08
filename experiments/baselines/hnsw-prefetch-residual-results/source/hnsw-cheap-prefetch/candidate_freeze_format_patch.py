from pathlib import Path
p=Path(__file__).resolve().parent/'candidate_final_reconcile.py'
s=p.read_text()
s=s.replace("selection[l]={'ordinary':ordinary[l],'bestcausalPQ':ranked[0],'runnerups_diagnostic_only':ranked[1:3]}","selection[l]={'ordinary':{'spec':ordinary[l]['spec'],'profile_path':str(pp),'validation_us':ordinary[l]['summary']['time_us'],'rows_file':ordinary[l]['rows_file']},'candidate':{'spec':ranked[0]['spec'],'profile_path':str(pp),'validation_us':ranked[0]['summary']['time_us'],'rows_file':ranked[0]['rows_file']},'runnerups_diagnostic_only':ranked[1:3]}")
s=s.replace("v['ordinary']['summary']['time_us']","v['ordinary']['validation_us']").replace("v['bestcausalPQ']['summary']['time_us']","v['candidate']['validation_us']").replace("v['bestcausalPQ']['spec']","v['candidate']['spec']")
p.write_text(s)

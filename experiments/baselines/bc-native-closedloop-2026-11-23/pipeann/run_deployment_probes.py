import pathlib,subprocess,json
r=pathlib.Path('/home/kec23008/bc-native-closedloop-20261123');idx=pathlib.Path('/mnt/nvme-pg/gc-anns-kec23008/bc-native-closedloop-20261123/pipeann/variants')
for nav,policy in [(1,'affinity'),(10,'affinity'),(10,'off')]:
 out=r/'runs'/f'pipe-deploy-pq-nav{nav}-{policy}'
 cmd=['python3',str(r/'staging/pipeann/probe_control.py'),str(out),'--index',str(idx/f'pq-nav{nav}/index'),'--split','profile','--kind','timing','--threads','8','--cpus','32-39','--mode','2','--nbr-type','pq','--width','8','--L','100','--mem-L','10','--budget-mib','256','--sqpoll',policy]
 subprocess.run(cmd,check=True)
 summary=json.loads((out/'summary.json').read_text());run=json.loads((out/'run.json').read_text())
 print(json.dumps({'probe':out.name,'recall':summary['recall_at_10'],'peak_rss_kib':run['gnu_time_peak_rss_kib'],'budget_pass':run['measured_budget_pass']}),flush=True)

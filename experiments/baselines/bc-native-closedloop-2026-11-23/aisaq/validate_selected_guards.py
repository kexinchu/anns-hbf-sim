#!/usr/bin/env python3
"""Shared-lock native paired checks for measured aligned AiSAQ configurations."""
from pathlib import Path
import csv,hashlib,json,os,re,subprocess
root=Path('/home/kec23008/bc-native-closedloop-20261123')
nvme=Path('/mnt/nvme-pg/gc-anns-kec23008/bc-native-closedloop-20261123/aisaq')
out=root/'aisaq/guarded-selected-preflight-v1';out.mkdir()
qroot=root/'aisaq/completion-guard-validation-v2'
env=os.environ.copy();env.update(LD_LIBRARY_PATH=str(root/'runtime/lib'),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
for key in list(env):
 if key.startswith('BC_'):env.pop(key)
report={'scope':'Paired native 2-query completion-guard correctness only, no throughput or recall selection','modes':{}}
for name,layout,extra in [('compact-resident','compact',[]),('full-aisaq','full',['--use_aisaq','-V','2']),('auto-resident','auto',[]),('auto-aisaq','auto',['--use_aisaq','-V','2','--pq_read_page_cache_size','4M'])]:
 mode=out/name;mode.mkdir();outputs={}
 for arm in ['control','metrics']:
  binary=root/'aisaq/bin'/('search_'+arm+'_cacheplus_v3')
  prefix=mode/arm
  cmd=['taskset','-c','32',str(binary),'--data_type','float','--dist_fn','l2','--index_path_prefix',str(nvme/layout/'sift'),'--query_file',str(qroot/'query2.fbin'),'--gt_file',str(qroot/'query2.truth'),'--result_path',str(prefix),'-K','10','-W','4','-L','20','-T','1','--num_nodes_to_cache','0',*extra]
  with (mode/(arm+'.stdout.log')).open('w') as fo,(mode/(arm+'.stderr.log')).open('w') as fe:
   done=subprocess.run(cmd,env=env,stdout=fo,stderr=fe,timeout=180)
  assert done.returncode==0,(name,arm,done.returncode)
  outputs[arm]={suffix:hashlib.sha256(Path(str(prefix)+suffix).read_bytes()).hexdigest() for suffix in ['_20_idx_uint32.bin','_20_dists_float.bin']}
  (mode/(arm+'.argv.json')).write_text(json.dumps(cmd,indent=2))
 assert outputs['control']==outputs['metrics'],name
 rows=list(csv.DictReader((mode/'metrics_20_bcstats.csv').open()))
 assert len(rows)==2
 report['modes'][name]={'output_hashes':outputs['control'],'requested_and_exact_completed_bytes':[int(row['graph_bytes'])+int(row['pq_bytes']) for row in rows],'exit_codes':[0,0],'paired_output_equal':True}
negative=(root/'aisaq/completion-guard-validation-v2/graph-short/stderr.log').read_text()
assert 'BC graph AIO completion length/error mismatch' in negative
report['graph_short_read_rejected']=negative
report['complete']=True
report['limitation']='Unrearranged compact-aisaq disk-PQ tail has a legitimate EOF short-read case; that mode is not included in the supported final candidate set. Failed/private-fixture attempts remain separately preserved.'
(out/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

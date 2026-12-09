"""Small parser/fault-injection check, not an ANNS experiment."""
import copy,hashlib,json,shutil,struct,subprocess,sys,tempfile
from pathlib import Path
SCRIPT=Path(__file__).with_name('audit_final_outputs.py').resolve()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def binfile(p,rows,code):p.write_bytes(struct.pack('<II',len(rows),len(rows[0]))+struct.pack('<'+code*(len(rows)*len(rows[0])),*[x for row in rows for x in row]))
def npy(p,values):
 h=repr({'descr':'<i8','fortran_order':False,'shape':(len(values),)}).encode();h+=b' '*((64-(10+len(h)+1)%64)%64)+b'\n';p.write_bytes(b'\x93NUMPY\x01\x00'+struct.pack('<H',len(h))+h+struct.pack('<'+'q'*len(values),*values))
root=Path(tempfile.mkdtemp(prefix='bc-final-audit-selftest-'));data=root/'data';data.mkdir();base=[[float(i),0.] for i in range(20)];queries=[[0.,0.],[19.,0.]];ids=[list(range(10)),list(range(19,9,-1))];dist=[[float(i*i) for i in range(10)] for _ in range(2)]
binfile(data/'base.fbin',base,'f');binfile(data/'test.fbin',queries,'f');binfile(data/'test.truth',ids,'I');npy(data/'test_qids.npy',[17,33]);files={x.name:{'sha256':sha(x)} for x in data.iterdir()};(data/'manifest.json').write_text(json.dumps({'complete':True,'outputs':files}))
selection={'selected':{x:{} for x in ['aisaq','starling','off','octopus','pipeann']},'runtime_fingerprints':{},'data_sha256':{'data/'+k:v['sha256'] for k,v in files.items()},'paired_ablations':[{'cached_key':'starling','control_key':'off'}]}
phase=root/'valid-phase';phase.mkdir();cases=[];rows=[]
for name,family,kind in [('aisaq','aisaq','timing'),('starling','starling','timing'),('off','starling','timing'),('octopus','octopus','timing'),('pipeann','pipeann','timing'),('pipeann-counter','pipeann','instrumented'),('anchor','anchor','timing')]:
 key='pipeann' if name=='pipeann-counter' else name;cid='test-b1-'+name;folder=phase/cid;folder.mkdir();fk='fingerprint:'+name;args=['--L','10','--width','4','--threads','1','--kind',kind];features={'block':1}
 if family!='anchor':features['selected_key']=key
 case={'id':cid,'family':family,'features':features,'args':args,'fingerprint_key':fk,'adapter':family+'/run.py'};cases.append(case)
 if family!='anchor' and not selection['selected'][key]:selection['selected'][key]['case']=case
 selected_ids=copy.deepcopy(ids);selected_dist=copy.deepcopy(dist)
 if name=='pipeann-counter':selected_ids[0][-1]=10;selected_dist[0][-1]=100.
 if name=='anchor':selected_ids[0][-1]=8;selected_dist[0][-1]=64.
 recall=sum(len(set(x)&set(y))/10 for x,y in zip(selected_ids,ids))/2
 cfg={'L':10,'width':4,'threads':1,'kind':kind,'split':'test','binary_sha256':'a'*64}
 binary='/frozen/'+family;selection['runtime_fingerprints'][fk]={'case_binding':{'binary':binary},'files':[{'path':binary,'sha256':'a'*64,'roles':['binary']},{'path':'/data/test.fbin','sha256':sha(data/'test.fbin'),'roles':['query']},{'path':'/data/test.truth','sha256':sha(data/'test.truth'),'roles':['truth']}]}
 if family=='aisaq':
  (folder/'config.json').write_text(json.dumps({'args':cfg,'binary_sha256':'a'*64}));prefix='results_10'
 elif family=='pipeann':
  (folder/'configuration.json').write_text(json.dumps(cfg));(folder/'native.L10.jsonl').write_text(''.join(json.dumps({'query_row':i,'ids':x,'distances':y})+'\n' for i,(x,y) in enumerate(zip(selected_ids,selected_dist))));(folder/'native.L10.meta.json').write_text('{}');prefix=None
 else:(folder/'case.json').write_text(json.dumps(cfg));prefix='native_10'
 if prefix:binfile(folder/(prefix+'_idx_uint32.bin'),selected_ids,'I');binfile(folder/(prefix+'_dists_float.bin'),selected_dist,'f')
 (folder/'summary.json').write_text(json.dumps({'recall_at_10':recall}));(folder/'run.json').write_text(json.dumps({'exit_code':0,'timed_out':False}))
 rows.append({'id':cid,'family':family,'case':case,'exit_code':0,'asset_verification_pass':True})
sel=root/'selection.json';sel.write_text(json.dumps(selection));(phase/'manifest.json').write_text(json.dumps({'spec':{'split':'test','selection_manifest_sha256':sha(sel),'cases':cases}}));(phase/'rows.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows));(phase/'complete.json').write_text('{"complete":true}')
cmd=[sys.executable,str(SCRIPT),'--selection',str(sel),'--results',str(phase),'--data-root',str(data),'--output',str(root/'valid-audit'),'--include-anchors','--partial']
assert subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE).returncode==0
report=json.loads((root/'valid-audit/summary.json').read_text());assert report['complete'] and report['anchor_audit_failures_not_selected']==['test-b1-anchor'];assert report['timing_counter_comparisons'][0]['queries_with_any_id_or_distance_difference']==1
coverage_cmd=[x for x in cmd if x!='--partial'];coverage_cmd[coverage_cmd.index('--output')+1]=str(root/'missing-coverage-audit')
assert subprocess.run(coverage_cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE).returncode==1
coverage=json.loads((root/'missing-coverage-audit/summary.json').read_text());assert any(x.startswith('coverage:') for x in coverage['failed_cases_or_pairs'])
bad=root/'bad-phase';shutil.copytree(phase,bad)
p=bad/'test-b1-pipeann/native.L10.jsonl';raw=[json.loads(x) for x in p.read_text().splitlines()];raw[0]['ids'][0]=999;p.write_text(''.join(json.dumps(x)+'\n' for x in raw))
p=bad/'test-b1-octopus/native_10_dists_float.bin';b=bytearray(p.read_bytes());struct.pack_into('<f',b,8,81.);struct.pack_into('<f',b,44,0.);p.write_bytes(b)
p=bad/'test-b1-aisaq/results_10_idx_uint32.bin';b=bytearray(p.read_bytes());struct.pack_into('<I',b,44,8);p.write_bytes(b)
cmd[cmd.index('--results')+1]=str(bad);cmd[cmd.index('--output')+1]=str(root/'bad-audit')
assert subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE).returncode==1
badreport=json.loads((root/'bad-audit/summary.json').read_text());assert {'test-b1-aisaq','test-b1-octopus','test-b1-pipeann'}<=set(badreport['failed_cases_or_pairs'])
print(json.dumps({'complete':True,'fixture_root':str(root),'valid_selected_passed':True,'anchor_failure_isolated':True,'pipe_timing_counter_difference_reported':True,'injected_range_duplicate_order_distance_faults_rejected':True,'missing_final_coverage_rejected':True}))

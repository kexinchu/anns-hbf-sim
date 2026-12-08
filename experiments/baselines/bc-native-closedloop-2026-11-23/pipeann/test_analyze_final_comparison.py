#!/usr/bin/env python3
"""Synthetic schema/adjudication tests only; never invoke a native engine."""
import copy,importlib.util,json,struct,tempfile,unittest
from pathlib import Path
spec=importlib.util.spec_from_file_location('audit',Path(__file__).with_name('analyze_final_comparison.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def dump(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
class AuditTest(unittest.TestCase):
 def setUp(self):
  self.t=tempfile.TemporaryDirectory();self.p=Path(self.t.name);self.r=self.p/'results';self.r.mkdir();self.sp=self.p/'selection.json';self.mp=self.p/'matrix.json'
  reqA=dict(family='starling',threads=8,budget_mib=256,target=.99);reqB=dict(reqA,family='pipeann')
  def case(family,cache):return dict(family=family,adapter='adapter.py',args=['--kind','timing','--L','20','--page-cache-pages',str(cache)],features={'threads':8})
  selected={'a':dict(case=case('starling',10),cells=[reqA],measurement_budget_mib=256),'b':dict(case=case('pipeann',0),cells=[reqB],measurement_budget_mib=256),'off':dict(case=case('starling',0),cells=[],inherited_requirements=[reqA],control_for=['a'],measurement_budget_mib=256)}
  cs=[];fps={}
  for b in range(1,6):
   for k in ['pre','a','b','off','post']:
    c=copy.deepcopy(case('anchor',0) if k in ['pre','post'] else selected[k]['case']);c.update(id=f'b{b}-{k}',budget_mib=256,fingerprint_key='fp-anchor' if k in ['pre','post'] else 'fp-'+k);c['features']['block']=b
    if k not in ['pre','post']:c['features']['selected_key']=k
    fp=dict(case_binding={'args':c['args'],'kind':'timing','split':'test','adapter':'/adapter','binary':'/binary'},files=[{'path':'/adapter','sha256':'adapterhash'},{'path':'/binary','sha256':'binaryhash'}]);fps[c['fingerprint_key']]=fp;cs.append(c)
  self.selection=dict(selected=selected,runner_sha256='runnerhash',runtime_fingerprints=fps,paired_ablations=[dict(cached_key='a',control_key='off')]);dump(self.sp,self.selection)
  self.matrix=dict(phase='-test',split='test',selection_manifest_sha256=m.sha(self.sp),cases=cs);dump(self.mp,self.matrix)
  self.manifest=dict(spec=self.matrix,matrix_sha256=m.sha(self.mp),script_sha256='runnerhash',runtime_fingerprints=fps);dump(self.r/'manifest.json',self.manifest)
  rows=[];ids=struct.pack('<II',1024,10)+struct.pack('<'+'I'*10240,*([*range(10)]*1024));dists=struct.pack('<II',1024,10)+struct.pack('<'+'f'*10240,*([float(i) for i in range(10)]*1024))
  for c in cs:
   k=c['id'].split('-')[-1];s=dict(queries=1024,qps={'a':125,'b':100,'off':100,'pre':110,'post':110}[k],recall_at_10=.995);d=self.r/c['id'];d.mkdir();dump(d/'summary.json',s);dump(d/'configuration.json',{'binary_sha256':'binaryhash'});dump(d/'run.json',dict(exit_code=0,timed_out=False,gnu_time_peak_rss_kib=100000,budget_mib=256));(d/'native_20_idx_uint32.bin').write_bytes(ids);(d/'native_20_dists_float.bin').write_bytes(dists)
   rows.append(dict(id=c['id'],case=c,family=c['family'],exit_code=0,asset_verification_pass=True,fingerprint_key=c['fingerprint_key'],adapter_sha256='adapterhash',summary=s,peak_rss_kib=100000))
  self.rows=rows;self.save_rows();dump(self.r/'complete.json',dict(complete=True,cases=len(rows),successful=len(rows)))
 def tearDown(self):self.t.cleanup()
 def save_rows(self):(self.r/'rows.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in self.rows))
 def run_audit(self):return m.analyze(self.sp,self.mp,self.r)
 def mutate_summary(self,id,**kw):
  row=next(x for x in self.rows if x['id']==id);row['summary'].update(kw);dump(self.r/id/'summary.json',row['summary']);self.save_rows()
 def test_exact_bootstrap_and_valid_control(self):
  z=self.run_audit();x=next(x for x in z['comparisons'] if x['numerator']=='a');self.assertEqual(x['ratio'],1.25);self.assertEqual(x['bootstrap_percentile95'],[1.25,1.25]);self.assertTrue(x['supported_at_least_10pct']);self.assertTrue(z['cache_ablations'][0]['full_output_parity']);self.assertEqual(x['bootstrap_resamples'],3125)
 def test_one_recall_failure_invalidates_cell(self):
  self.mutate_summary('b3-a',recall_at_10=.98);z=self.run_audit();self.assertFalse(next(c for c in z['cells'] if c['selected_key']=='a')['eligible']);self.assertFalse(z['cache_ablations'][0]['requirements'][0]['supported_at_least_10pct'])
 def test_aux_memory_cap_inherited(self):
  r=next(r for r in self.rows if r['id']=='b2-off');r['peak_rss_kib']=270000;d=read=m.read(self.r/'b2-off/run.json');d['gnu_time_peak_rss_kib']=270000;dump(self.r/'b2-off/run.json',d);self.save_rows();z=self.run_audit();self.assertFalse(next(c for c in z['cells'] if c['selected_key']=='off')['eligible'])
 def test_full_distance_bytes_required(self):
  p=self.r/'b4-off/native_20_dists_float.bin';b=bytearray(p.read_bytes());b[-4:]=struct.pack('<f',99.);p.write_bytes(b);z=self.run_audit();self.assertFalse(z['cache_ablations'][0]['full_output_parity']);self.assertFalse(z['cache_ablations'][0]['requirements'][0]['supported_at_least_10pct'])
 def test_drift_keeps_all_blocks_blocks_claim(self):
  self.mutate_summary('b2-post',qps=140);z=self.run_audit();self.assertTrue(z['anchor_nonstationary']);self.assertEqual(len(z['points']['a']['runs']),5);self.assertFalse(any(x['supported_at_least_10pct'] for x in z['comparisons']))
 def test_missing_row_fails_closed(self):
  self.rows.pop();self.save_rows()
  with self.assertRaisesRegex(ValueError,'incomplete matrix'):self.run_audit()
 def test_binary_drift_invalidates_run(self):
  dump(self.r/'b1-a/configuration.json',{'binary_sha256':'changed'});z=self.run_audit();self.assertFalse(z['points']['a']['all_runs_valid']);self.assertFalse(next(c for c in z['cells'] if c['selected_key']=='a')['eligible'])
 def test_concurrent_load_no_claim(self):
  z=m.analyze(self.sp,self.mp,self.r,True);self.assertFalse(any(x['supported_at_least_10pct'] for x in z['comparisons']))
 def test_selection_hash_change_fails(self):
  self.sp.write_text(self.sp.read_text()+'\n')
  with self.assertRaisesRegex(ValueError,'selection hash'):self.run_audit()
if __name__=='__main__':unittest.main()

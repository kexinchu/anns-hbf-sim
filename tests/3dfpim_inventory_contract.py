"""Exercise receipt failure handling with controlled Git responses, without donor/network."""
import json, os, pathlib, subprocess, sys, tempfile
ROOT=pathlib.Path(__file__).resolve().parents[1]
SCRIPT=ROOT/'scripts/audit_3dfpim_inputs.py'
PIN='bd17a3a3c7a6a2ef98beb7a5379e2110f94df706'
with tempfile.TemporaryDirectory() as directory:
 root=pathlib.Path(directory);bin=root/'bin';bin.mkdir()
 git=bin/'git'
 git.write_text('#!'+sys.executable+'\nimport os,sys\nif "rev-parse" in sys.argv: print(os.environ["TEST_REVISION"])\nelse: sys.exit(int(os.environ["TEST_DIRTY"]))\n')
 git.chmod(0o755)
 donor=root/'donor';base=donor/'3DFPIM-NVSim';params=base/'tech_params';params.mkdir(parents=True)
 for name in ['README.md','main.cpp','SubArray.cpp','InputParameter.cpp','Result.cpp','MemCell.cpp','Wire.cpp','3D_NAND_128G.cfg','3D_NAND.cell','tech_params/Calculate.py']:
  (base/name).write_text('synthetic inventory fixture\n')
 template=params/'example.cfg';template.write_text('[temperature]\nTEMP = FIXME\n')
 out=root/'receipt.json'
 env=dict(os.environ,PATH=str(bin)+os.pathsep+os.environ['PATH'],TEST_REVISION=PIN,TEST_DIRTY='0')
 negatives=0
 for optimized in [False,True]:
  cmd=[sys.executable]+(['-O'] if optimized else [])+[str(SCRIPT),str(donor),str(out)]
  good=subprocess.run(cmd,env=env,capture_output=True,text=True)
  assert good.returncode==0,good.stderr
  report=json.loads(out.read_text())
  assert len(report['unpopulated_parameters'])==1 and len(report['missing_generated_files'])==6
  for flag in ['config_file_presence_complete','physical_parameters_validated','haven_topology_matched','fit_performed','hardware_calibrated','paper_curve_reproduced','performance_ready']:
   assert report[flag] is False
  for case in ['wrong_revision','dirty_source','malformed_template','missing_source']:
   out.write_text('{"performance_ready":true}')
   case_env=dict(env)
   if case=='wrong_revision':case_env['TEST_REVISION']='0'*40
   if case=='dirty_source':case_env['TEST_DIRTY']='1'
   if case=='malformed_template':template.write_text('invalid config\n')
   if case=='missing_source':(base/'Wire.cpp').unlink()
   try:
    result=subprocess.run(cmd,env=case_env,capture_output=True,text=True)
    assert result.returncode!=0,(optimized,case)
    assert not out.exists(),(optimized,case,'stale success survived')
    negatives+=1
   finally:
    template.write_text('[temperature]\nTEMP = FIXME\n')
    (base/'Wire.cpp').write_text('synthetic inventory fixture\n')
 print(f'PASS: 2 incomplete-source inventories, {negatives} fail-closed negatives including python -O; no physical validation')

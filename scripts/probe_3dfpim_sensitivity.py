"""Pinned donor sensitivity experiment. Synthetic inputs are NOT calibration data."""
import configparser,hashlib,json,pathlib,subprocess,sys
ROOT=pathlib.Path(__file__).resolve().parents[1]
donor=pathlib.Path(sys.argv[1]).resolve();out=pathlib.Path(sys.argv[2]).resolve()
out.mkdir(parents=True,exist_ok=False)
subprocess.run([sys.executable,str(ROOT/'scripts/audit_3dfpim_inputs.py'),str(donor),str(out/'inventory.json')],check=True)
base=donor/'3DFPIM-NVSim';template=base/'tech_params/example.cfg'
values={'TEMP':'300','STAIR_LENGTH':'725e-9','NUM_STAIRS':'17','TRENCH_WIDTH':'200e-9','Barrier_width':'2e-9','L_g':'30e-9','L_g_tr':'30e-9','r_f':'30e-9','t_si':'10e-9','t_1':'2e-9','t_2':'3e-9','t_3':'4e-9','t_4':'5e-9','W_f':'150e-9','H_f':'150e-9'}
records=[]
for label,changes in [('base',{}),('tr_length_double',{'L_g_tr':'60e-9'}),('wl_length_double',{'L_g':'60e-9'})]:
 case=out/label;case.mkdir();parser=configparser.ConfigParser(interpolation=None);parser.optionxform=str;parser.read(template)
 for section in parser.sections():
  for key,value in parser.items(section):
   if 'FIXME' in value:parser[section][key]=dict(values,**changes)[key]
 cfg=case/'synthetic.cfg'
 with cfg.open('w') as stream:parser.write(stream)
 run=subprocess.run([sys.executable,str(base/'tech_params/Calculate.py'),str(cfg)],cwd=case,capture_output=True,text=True)
 (case/'stdout.txt').write_text(run.stdout);(case/'stderr.txt').write_text(run.stderr)
 (case/'status.json').write_text(json.dumps({'exit':run.returncode})+'\n')
 if run.returncode:raise RuntimeError(f'generator failed: {label}')
 hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((case/'config').iterdir())}
 records.append(dict(case=label,synthetic_inputs=dict(values,**changes),generated_sha256=hashes))
(out/'experiment.json').write_text(json.dumps(dict(source_revision=json.loads((out/'inventory.json').read_text())['revision'],cases=records,synthetic=True,fit_performed=False,hardware_calibrated=False,paper_curve_reproduced=False,performance_ready=False),indent=2)+'\n')
print('Collected three synthetic donor executions; no physical calibration')

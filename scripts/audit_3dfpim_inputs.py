"""Read-only input inventory for the pinned upstream source; no eval or fitting."""
import configparser,hashlib,json,pathlib,subprocess,sys
PIN='bd17a3a3c7a6a2ef98beb7a5379e2110f94df706'
root=pathlib.Path(sys.argv[1]).resolve();out=pathlib.Path(sys.argv[2])
# Invalidate any earlier receipt before touching an untrusted source tree.
out.unlink(missing_ok=True)
revision=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
if revision != PIN:
 raise ValueError('unexpected upstream revision')
subprocess.run(['git','-C',str(root),'diff','--exit-code','HEAD','--','3DFPIM-NVSim'],check=True,capture_output=True)
base=root/'3DFPIM-NVSim';template=base/'tech_params/example.cfg'
parser=configparser.ConfigParser(interpolation=None);parser.optionxform=str
with template.open() as stream:parser.read_file(stream)
unresolved=[dict(section=section,key=key,expression=value) for section in parser.sections() for key,value in parser.items(section) if 'FIXME' in value]
needed=['stringWire.cfg','contactWire.cfg','wordlineWire.cfg','selectlineWire.cfg','parasitic.cfg','cellDimension.cfg']
missing=[str(pathlib.Path('tech_params/config')/name) for name in needed if not (base/'tech_params/config'/name).is_file()]
paths=['README.md','main.cpp','SubArray.cpp','InputParameter.cpp','Result.cpp','MemCell.cpp','Wire.cpp','3D_NAND_128G.cfg','3D_NAND.cell','tech_params/Calculate.py','tech_params/example.cfg']
report=dict(source='https://github.com/SNU-HPCS/3D-FPIM',revision=revision,source_sha256={name:hashlib.sha256((base/name).read_bytes()).hexdigest() for name in paths},unpopulated_parameters=unresolved,missing_generated_files=missing,config_file_presence_complete=not unresolved and not missing,physical_parameters_validated=False,haven_topology_matched=False,fit_performed=False,hardware_calibrated=False,paper_curve_reproduced=False,performance_ready=False)
out.write_text(json.dumps(report,indent=2)+'\n')
print(f'Pinned input inventory: {len(unresolved)} placeholders, {len(missing)} missing generated files; no physical validation')

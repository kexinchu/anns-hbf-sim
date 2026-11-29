"""Shift actual donor refresh target by one bank; independent matrix must reject."""
import pathlib,subprocess,sys,tempfile,json
ROOT=pathlib.Path(__file__).resolve().parents[1]
out=pathlib.Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
source=(ROOT/'vendor/HBXim/src/physical/hbm/hbm_device.cpp').read_text()
needle='static_cast<std::size_t>(group) * config_.banks_per_group + command]);'
assert source.count(needle)==1
mutant=source.replace(needle,'static_cast<std::size_t>(group) * config_.banks_per_group + ((command + 1) % config_.banks_per_group)]);')
with tempfile.TemporaryDirectory() as tmp:
 p=pathlib.Path(tmp);(p/'device.cpp').write_text(mutant)
 cmd=['c++','-std=c++20','-O2','-I'+str(ROOT/'vendor/HBXim/src'),str(ROOT/'src/hbm_same_bank_contract.cpp'),str(p/'device.cpp'),str(ROOT/'vendor/HBXim/src/physical/address_heatmap.cpp'),'-o',str(p/'probe')]
 build=subprocess.run(cmd,capture_output=True,text=True,timeout=180)
 (out/'build.txt').write_text(build.stdout+build.stderr);assert build.returncode==0,build.stderr
 run=subprocess.run([str(p/'probe')],capture_output=True,text=True,timeout=30)
 (out/'stdout.txt').write_text(run.stdout);(out/'stderr.txt').write_text(run.stderr)
 assert run.returncode!=0 and 'same-bank refresh scope mismatch' in run.stderr
 (out/'verdict.json').write_text(json.dumps(dict(mutant='shift_same_bank_refresh_target',exit=run.returncode,rejected=True,hardware_calibrated=False),indent=2)+'\n')
print('PASS: actual donor target-bank mutation rejected')

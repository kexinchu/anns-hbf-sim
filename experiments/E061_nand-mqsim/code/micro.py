"""Archive correctness probes and all comparison traces, using fresh run IDs."""
import json, platform, re, shutil, subprocess, sys, shlex
from pathlib import Path
from matrix import E, ROOT, now, rel, dump, sha

def main(rid,build):
    if ROOT!=Path.cwd() or not re.fullmatch('micro-[0-9]+',rid):
        raise ValueError('run from project root with micro-NNN')
    run=E/'results'/rid
    run.mkdir()
    raw=run/'raw'
    raw.mkdir()
    meta=dict(run_id=rid,experiment_id='E061',status='running',created_at=now(),started_at=now(),
        command=shlex.join([sys.executable,'-B',*sys.argv]),working_directory=str(ROOT),exit_code=1,
        environment=dict(resource='correctness only',platform=platform.platform(),python=platform.python_version()),
        dataset=dict(name='synthetic command and media fixtures',source='tests/mqsim_media.py',seed='deterministic'),
        source_versions=dict(git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            pins=json.loads(Path('pins.json').read_text()),sha256={}),
        config_paths=[rel(E/'configs/protocol.md')],raw_paths=[])
    dump(run/'run.json',meta)
    try:
        for file in ['src/mqsim_nand_probe.cpp','src/mqsim_nand.hpp','src/mqsim_nand.cpp','src/nand_read.hpp',
                     'src/anns_sg3_replay.cpp','src/sg3_profile.hpp','cmake/MQSim.cmake','CMakeLists.txt',
                     'tests/mqsim_media.py','tests/nand_mixed_probe.cpp',__file__,E/'code/matrix.py']:
            p=Path(file).resolve()
            dest=raw/'source'/rel(p)
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(p,dest)
            meta['source_versions']['sha256'][rel(p)]=sha(dest)
        tools=['anns_sg3_replay','mqsim_nand_probe','nand_mixed_probe']
        for exe in tools: shutil.copy2(Path(build)/exe,raw)
        with (raw/'console.log').open('x') as f:
            subprocess.run([sys.executable,'-B',raw/'source/tests/mqsim_media.py',
                            *(raw/x for x in tools),raw/'comparison'],check=True,stdout=f,stderr=subprocess.STDOUT)
        meta.update(status='completed',exit_code=0)
    except BaseException as ex:
        meta.update(status='failed',notes=repr(ex))
        raise
    finally:
        paths=sorted(p for p in raw.rglob('*') if p.is_file())
        meta.update(finished_at=now(),raw_paths=[rel(p) for p in paths if p.stat().st_size],
                    raw_sha256={rel(p):sha(p) for p in paths})
        dump(run/'run.json',meta)
if __name__=='__main__': main(*sys.argv[1:])

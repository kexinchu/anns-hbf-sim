"""Prove the 4 KiB wire contract detects treating host retry stages as ordinary cache reads."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[2]
ANCHORS=(("if (t.input.command.retry_stage) return false;",""),
         ("if(!t.input.command.retry_stage && cache_.contains(*p.target))","if(cache_.contains(*p.target))"))


def run(build):
    overlay=build/"eventlab-overlay"
    library=build/"eventlab/libhbf_eventlab.a"
    test=ROOT/"tests/hbf_read_retry_wire.cpp"
    source=overlay/"src/runtime/device_driver.cpp"
    with tempfile.TemporaryDirectory() as folder:
        work=Path(folder)
        exe=work/"wire"
        command=["c++","-std=c++20","-O2","-I",str(overlay/"include")]
        subprocess.run([*command,str(test),str(library),"-o",str(exe)],check=True)
        baseline=subprocess.run([str(exe)],capture_output=True,check=True,text=True)
        changed=source.read_text()
        for old,new in ANCHORS:
            assert changed.count(old)==1,old
            changed=changed.replace(old,new)
        (work/"device_driver.cpp").write_text(changed)
        obj=work/"device_driver.o"
        subprocess.run([*command,"-I",str(source.parent),"-c",str(work/"device_driver.cpp"),"-o",str(obj)],check=True)
        subprocess.run([*command,str(test),str(obj),str(library),"-o",str(exe)],check=True)
        def disable_core(): resource.setrlimit(resource.RLIMIT_CORE,(0,0))
        mutant=subprocess.run([str(exe)],capture_output=True,text=True,preexec_fn=disable_core)
        reason="missing device or host status"
        assert mutant.returncode!=0 and reason in mutant.stderr,mutant
        return dict(reference_library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
                    input_translation_unit_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    test_sha256=hashlib.sha256(test.read_bytes()).hexdigest(),removed=[a for a,_ in ANCHORS],
                    reference_stdout=baseline.stdout.strip(),mutant_returncode=mutant.returncode,
                    rejected_by=reason)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build",type=Path,default=ROOT/"build/hbf-ftl-audit/uecc-overlay-check")
    p.add_argument("--out",type=Path,default=Path(__file__).with_name("cache-bypass-mutation.json"))
    a=p.parse_args()
    a.out.write_text(json.dumps(run(a.build.resolve()),indent=2)+"\n")

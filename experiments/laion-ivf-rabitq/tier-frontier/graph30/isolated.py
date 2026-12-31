"""Run the quiet BANG sweep while a specific concurrent packer is suspended."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def state(pid):
    text=Path(f'/proc/{pid}/stat').read_text().rpartition(') ')[2].split()
    return text[0],int(text[19])


def resume(pid, started):
    try:
        if state(pid)[1]==started:
            os.kill(pid,signal.SIGCONT)
    except FileNotFoundError:
        pass


def monitor(parent, pid, generation, deadline):
    for _ in range(deadline):
        time.sleep(1)
        if os.getppid()!=parent: break
    resume(pid,generation)
    os._exit(0)


def main(pid):
    cmd=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
    assert Path(os.fsdecode(cmd[0])).name=='pack' and cmd[1]==b'pack'
    status,generation=state(pid)
    assert status!='T', 'another controller has already suspended this process'
    parent=os.getpid()
    watcher=os.fork()
    if watcher==0:
        monitor(parent,pid,generation,480)
    try:
        os.kill(pid,signal.SIGSTOP)
        start=time.monotonic()
        while state(pid)[0]!='T':
            if time.monotonic()-start>30: raise TimeoutError('waiting for pack to suspend')
            time.sleep(.1)
        print('suspended',pid,time.strftime('%FT%TZ',time.gmtime()),flush=True)
        subprocess.run([sys.executable,'-u',Path(__file__).with_name('quiet.py')],check=True,timeout=450)
        assert state(pid)[0]=='T', 'quiet window was interrupted'
    finally:
        resume(pid,generation)
        print('resumed',pid,time.strftime('%FT%TZ',time.gmtime()),flush=True)
        try:
            os.kill(watcher,signal.SIGTERM)
        except ProcessLookupError:
            pass
        os.waitpid(watcher,0)
        # These are independent byte-identical tmpfs convenience copies.
        for width in (128,224):
            Path(f'/dev/shm/anns-hbf-laion30.pq{width}').unlink(missing_ok=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('pack_pid',type=int)
    main(p.parse_args().pack_pid)

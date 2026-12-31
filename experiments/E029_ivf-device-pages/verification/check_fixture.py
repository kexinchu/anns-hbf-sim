"""Compare the native input reader used by gpu-002 to original mmap bytes without a GPU."""
import argparse
import ctypes
from pathlib import Path
import sys

import numpy as np

from baselines import ROOT

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'code'))
from live_fixture_aio import FixtureAIO


def main(raw):
    root = ROOT / 'build/laion-ivf'
    sources = [('code','30m.refine.pages','strict256/code_disk.so',7_500_000),
               ('raw','30m.f16','scale/disk.so',0)]
    with np.load(raw/'pages.npz') as archive:
        for kind,filename,library,base in sources:
            pages = archive[kind+'_pages']
            sampled = np.unique(pages[np.linspace(0,len(pages)-1,128,dtype=int)]) - base
            path = root/'scale/data'/filename
            original = np.memmap(path,mode='r',dtype='u1').reshape(-1,4096)
            reader = FixtureAIO(original, len(sampled), ctypes.CDLL(str(root/library)))
            try:
                np.testing.assert_array_equal(reader.read(sampled), original[sampled])
            finally:
                reader.library.disk_close()
            print(f'{kind}: {len(sampled)} reads matched original mmap, every byte checked')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw',type=Path)
    main(p.parse_args().raw)

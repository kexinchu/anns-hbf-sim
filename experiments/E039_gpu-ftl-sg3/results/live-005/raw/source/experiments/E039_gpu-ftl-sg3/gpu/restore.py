"""Materialize a compact E039 archive into a fresh directory or just verify its hashes."""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import numpy as np


def recover(archive, out=None):
    with (archive/'summary.json').open() as fp:
        source = json.load(fp)
    if source.get('status') != 'completed':
        raise ValueError('archive was not completed')
    expected = source['outputs']
    ranges = archive/'ranges.npz'
    with ranges.open('rb') as fp:
        if hashlib.file_digest(fp, 'sha256').hexdigest() != expected['ranges.npz']:
            raise ValueError('incorrect descriptor digest')
    if out is not None:
        out.mkdir()
    result = {}
    with np.load(ranges, allow_pickle=False) as groups:
        if len(groups.files) != 64:
            raise ValueError('expected 64 groups')
        for rep in range(2):
            name = f'commands{rep}.bin'
            sink = (out/name).open('xb') if out is not None else nullcontext()
            digest = hashlib.sha256()
            count = 0
            with sink as fp:
                for group in range(32):
                    k, j = divmod(group, 2)
                    descriptors = groups[f'sq-{16*rep+k:02}-{j}']
                    if (descriptors.dtype != '<i4' or descriptors.ndim != 2 or descriptors.shape[1] != 4
                            or not 0 < len(descriptors) <= 16384):
                        raise ValueError('invalid range table')
                    first, length, _, dst = descriptors.astype('i8').T
                    if (np.any(first < 0) or np.any(first + length > 9375000) or
                            np.any(length <= 0) or np.any(first//100 != (first+length-1)//100)):
                        raise ValueError('invalid page interval')
                    n = int(length.sum())
                    if not (0 < n <= 524288 and (j or n == 524288)):
                        raise ValueError('unexpected group size')
                    rid = np.repeat(np.arange(len(first)), length)
                    delta = np.arange(n) - (np.cumsum(length)-length)[rid]
                    page, slot = first[rid]+delta, dst[rid]+delta
                    if not np.array_equal(np.sort(slot), np.arange(n)+j*524288):
                        raise ValueError('invalid group landing positions')
                    commands = np.empty((n, 4), '<u4')
                    commands[:, 0] = page//16*64
                    commands[:, 1] = slot
                    commands[:, 2] = 64+page%16
                    commands[:, 3] = group+1
                    digest.update(commands)
                    count += n
                    if fp:
                        commands.tofile(fp)
            result[name] = digest.hexdigest()
            if count != 11559448 or result[name] != expected[name]:
                raise ValueError('incorrect reconstructed command digest')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    print(json.dumps(recover(args.archive, args.out), indent=2))

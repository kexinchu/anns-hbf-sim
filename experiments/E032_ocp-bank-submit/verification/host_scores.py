"""CPU validation of the SQ layout on actual FP16 payloads, independent of CUDA availability."""
import argparse
import csv
import ctypes as C
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
SOURCE = ROOT/'build/tier30/spann'
E031 = EXP.parent/'E031_spann-segment-submit'
ORACLE = EXP.parent/'E025_shared-page/results/gpu-001/raw'


def lib_in(directory):
    so = directory/'host.so'
    subprocess.run(['g++','-O3','-fPIC','-shared','-std=c++17','-mf16c','-mfma','-mavx2',
                    str(EXP/'verification/host_receive.cpp'),'-o',str(so)],check=True)
    lib = C.CDLL(str(so))
    ptr = C.c_void_p
    lib.receive.argtypes = [ptr,C.c_int,C.c_int,ptr,ptr,C.c_uint]
    lib.distances.argtypes = [ptr,C.c_uint64,ptr,ptr,ptr,C.c_uint,ptr,ptr]
    lib.receive.restype = lib.distances.restype = C.c_bool
    return lib


def layout(ids, offsets):
    # Reproduce E004's stable tuple sort and verify the archived inverse table checksum.
    signatures = np.full(30_000_000,2**51-1,dtype='u8')
    for h in reversed(range(len(offsets)-1)):
        selected = ids[offsets[h]:offsets[h+1]]
        signatures[selected] = (signatures[selected]>>17)|(h<<34)
    order = np.argsort(signatures,kind='stable')
    positions = np.empty(len(order),'i4')
    positions[order] = np.arange(len(order),dtype='i4')
    manifest = EXP.parent/'E004_single-copy-layout/results/layout-001/raw/input-sha256.json'
    assert sha256(positions).hexdigest() == json.loads(manifest.read_text())['tuple-slot']
    return positions


def run(out, smoke, lib):
    offsets_file = np.load(SOURCE/'directory.npz')
    offsets, sectors = offsets_file['record_offsets'],offsets_file['offsets']
    ids = np.memmap(SOURCE/'posting_ids.i32','<i4','r')
    positions = layout(ids,offsets)
    with np.load(SOURCE/'staged/p35.npz') as z:
        ranks,active,answers = z['selected_heads'],z['active'],z['answers']
    q = np.load(ROOT/'build/laion-ivf/graph-v1/query.npy')[:1024]
    with np.load(ORACLE/'trace.npz') as z:
        cuts,keys = z['cuts'],z['keys'][:,0]
    pages = np.memmap(ORACLE/'old.pages.i32','<i4','r')
    masks = np.memmap(ORACLE/'masks.u8','u1','r',shape=(6,len(pages)))[0]
    with (E031/'results/scores-001/raw/scores.csv').open() as f:
        gold = {(int(r['batch']),int(r['grain'])):r for r in csv.DictReader(f)}
    rows = np.arange(16)
    first = np.array([next((i for i in range(4) if m&(1<<i)),0) for m in rows])
    width = np.array([int(m).bit_length() for m in rows])-first
    media = np.full(len(positions),-1,'i8')
    page_slot = np.full(len(positions)//4,-1,'i4')
    with (SOURCE/'posting.f16.img').open('rb') as fp, (out/'commands.bin').open('xb') as wire, (out/'scores.csv').open('x') as table:
        writer = csv.writer(table)
        writer.writerow('batch grain queries records pages distance_sha256 top_sha256'.split())
        for b in range(1 if smoke else 32):
            query = slice(b*64,b*64+64)
            heads,owners = ranks[query][active[query]],np.nonzero(active[query])[0]
            unique = np.unique(heads)
            sizes = {h:int(sectors[h+1]-sectors[h])*4096 for h in unique}
            backing = np.empty(sum(sizes.values()),'u1')
            start=0
            for h in unique:
                nbytes=sizes[h]
                fp.seek(int(sectors[h])*4096)
                assert fp.readinto(backing[start:start+nbytes])==nbytes
                a,z=offsets[h:h+2]
                ext=ids[a:z]
                stored=np.ndarray(len(ext),'<u4',backing,offset=start,strides=(1028,))
                np.testing.assert_array_equal(ext,stored)
                media[positions[ext]]=start+4+1028*np.arange(len(ext),dtype='i8')
                start+=nbytes
            ext=np.concatenate([ids[offsets[h]:offsets[h+1]] for h in heads])
            phys=np.ascontiguousarray(positions[ext])
            ends=np.r_[0,np.cumsum(np.bincount(owners,weights=np.diff(offsets)[heads],minlength=64),dtype='i8')]
            pg=pages[cuts[b]:cuts[b+1]]
            mask=masks[cuts[b]:cuts[b+1]]
            cmd=np.column_stack((pg//16*64+first[mask]*16,(pg%16)+(width[mask]<<4))).astype('<u4')
            wire.write(cmd)
            page_slot[pg]=np.arange(len(pg),dtype='i4')
            for grain in (0,262144):
                received=np.full(4*len(pg),-1,'i8')
                step=grain or len(pg)
                for lo in range(0,len(pg),step):
                    assert lib.receive(cmd.ctypes.data,lo,min(lo+step,len(pg)),media.ctypes.data,received.ctypes.data,len(page_slot))
                dist=np.empty(len(phys),'f4')
                for i,(a,z) in enumerate(zip(ends[:-1],ends[1:],strict=True)):
                    assert lib.distances(backing.ctypes.data,backing.nbytes,received.ctypes.data,page_slot.ctypes.data,
                                         phys[a:z].ctypes.data,z-a,q[(b%16)*64+i].ctypes.data,dist[a:z].ctypes.data)
                bits=dist.view('u4')
                values=(bits.astype('u8')<<32)|ext.astype('u8')
                top=np.stack([np.unique(np.r_[keys[b,0,i],values[a:z]])[:10]
                              for i,(a,z) in enumerate(zip(ends[:-1],ends[1:],strict=True))])
                np.testing.assert_array_equal(top,keys[b,-1])
                np.testing.assert_array_equal(top.astype('i4'),answers[query])
                hashes=sha256(bits).hexdigest(),sha256(top).hexdigest()
                assert hashes==(gold[b,grain]['distance_sha256'],gold[b,grain]['top_sha256'])
                writer.writerow((b,grain,64,len(phys),len(pg),*hashes))
            table.flush()
            page_slot[pg]=-1
            del backing
            print('validated host payload and both candidate arrays for batch',b,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    with TemporaryDirectory() as tmp:
        run(args.out,args.smoke,lib_in(Path(tmp)))

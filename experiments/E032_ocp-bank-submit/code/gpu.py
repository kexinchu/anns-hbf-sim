"""Verify or time the GPU OCP SQ producer on E031's frozen LAION 30M workload."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
E031=HERE.parents[1]/'E031_spann-segment-submit'
sys.path.insert(0,str(E031/'code'))
import gpu as producer
import scores


def compile_offline(out,header):
    """Compile both variants without allocating a device context or launching kernels."""
    from cupy._core.core import _get_header_dir_path
    from cuda.bindings import nvrtc
    from submit import SOURCE_PATHS
    target='89'  # architecture of the RTX 4060 Laptop used in the producer runs
    includes=('-std=c++17','-I'+os.environ['CUDA_PATH']+'/include',
              '-I'+_get_header_dir_path()+'/cupy/_cccl/libcudacxx')
    def require(status):
        if status!=nvrtc.nvrtcResult.NVRTC_SUCCESS:
            raise RuntimeError(f'NVRTC failed with {status}')
    options=[o.encode() for o in (*includes,'--device-as-default-execution-space','--gpu-architecture=sm_'+target)]
    manifest=[]
    for abi,prefix in [('legacy',''),('ocp',header)]:
        for stage,files in [('producer',[*SOURCE_PATHS,E031/'code/segment.cu']),
                            ('receiver',[SOURCE_PATHS[0],E031/'code/score_check.cu'])]:
            source=prefix+'\n'+'\n'.join(p.read_text() for p in files)
            rc,program=nvrtc.nvrtcCreateProgram(source.encode(),b'kernel.cu',0,[],[])
            require(rc)
            try:
                (rc,)=nvrtc.nvrtcCompileProgram(program,len(options),options)
                if rc!=nvrtc.nvrtcResult.NVRTC_SUCCESS:
                    status,size=nvrtc.nvrtcGetProgramLogSize(program)
                    require(status)
                    log=bytes(size)
                    require(nvrtc.nvrtcGetProgramLog(program,log)[0])
                    raise RuntimeError(log.rstrip(b'\0').decode())
                rc,size=nvrtc.nvrtcGetCUBINSize(program)
                require(rc)
                binary=bytes(size)
                require(nvrtc.nvrtcGetCUBIN(program,binary)[0])
            finally:
                require(nvrtc.nvrtcDestroyProgram(program)[0])
            name=f'{abi}-{stage}.cubin'
            with (out/name).open('xb') as dest:
                dest.write(binary)
            manifest.append(dict(abi=abi,stage=stage,target=target,bytes=len(binary),binary=name))
    (out/'compile.json').write_text(json.dumps(manifest,indent=2)+'\n')


def expected_wire(pages,first,width):
    local_page,channel=np.divmod(pages,16)
    return local_page*64+first.astype('i4')*16,channel+16*width.astype('i4')


def media_index(pages):
    # Image layout supplied independently by the fixture writer, in channel-major
    # NAND order; holes and padding have no payload and must never be referenced.
    local,channel=np.divmod(pages,16)
    linear,bank=np.divmod(local,16)
    page_in_bank,die=np.divmod(linear,4)
    blocks=(7500000+16*4*16*256-1)//(16*4*16*256)
    key=(((channel*4+die)*16+bank)*blocks*256)+page_in_bank
    slots=np.full(16*4*16*blocks*256,-1,'i4')
    slots[key]=np.arange(len(key),dtype='i4')
    return slots


def bound_shared_vram():
    import cupy as cp
    free,total=cp.cuda.runtime.memGetInfo()
    allowance=(7<<30)-(total-free)-(192<<20)
    if allowance < (1<<30):
        raise RuntimeError(f'insufficient free VRAM inside 7 GiB: {allowance} bytes')
    cp.get_default_memory_pool().set_limit(size=allowance)


def verify(args,grains,header):
    with (E031/'results/scores-001/raw/scores.csv').open() as source:
        reference={(int(r['batch']),int(r['grain'])):r for r in csv.DictReader(source)}
    with np.load(scores.ORACLE/'trace.npz') as trace:
        cuts=trace['cuts']
    masks=np.memmap(scores.ORACLE/'masks.u8','u1','r',shape=(6,int(cuts[-1])))
    first=producer.prior.FIRST
    width=producer.prior.WIDTH
    previous=None
    with (args.out/'commands.bin').open('xb') as wire:
        def check_batch(b,g,pages,sq,epoch,score_hash,top_hash):
            nonlocal previous
            mask=masks[0,cuts[b]:cuts[b+1]]
            local,control=expected_wire(pages,first[mask],width[mask])
            np.testing.assert_array_equal(sq[:,0],local)
            np.testing.assert_array_equal(sq[:,1],np.arange(len(pages)))
            np.testing.assert_array_equal(sq[:,2],control)
            np.testing.assert_array_equal(sq[:,3],epoch)
            address_words=np.ascontiguousarray(sq[:,[0,2]],dtype='<u4')
            if g==0:
                previous=address_words
                if wire.tell()!=cuts[b]*8:
                    raise RuntimeError(f'batch {b} stream offset mismatch')
                wire.write(address_words)
            else:
                np.testing.assert_array_equal(address_words,previous)
            gold=reference[b,g]
            if (score_hash,top_hash)!=(gold['distance_sha256'],gold['top_sha256']):
                raise RuntimeError(f'E031 candidate distance/top-10 mismatch at batch {b}, grain {g}')
        kwargs={}
        if args.low_vram:
            from gpu_fixture import HostFixture, TILE_PAGES
            bound_shared_vram()
            kwargs=dict(fixture_factory=HostFixture,tile_pages=TILE_PAGES)
        scores.run(args,grains,header,media_index,check_batch,**kwargs)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['scores','timing','compile'])
    p.add_argument('out',type=Path)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--reverse',action='store_true')
    p.add_argument('--low-vram',action='store_true',help='functional check with a 64 MiB media tile')
    p.add_argument('--co-resident',action='store_true',help='bound VRAM during explicitly shared diagnostics')
    args=p.parse_args()
    cfg=json.loads((HERE.parent/'configs/paired.json').read_text())
    grains=tuple(cfg['grains'])
    header=(HERE/'address.hpp').read_text()+'\n'+(HERE/'gpu_wire.hpp').read_text()
    if args.low_vram and args.action!='scores':
        p.error('--low-vram is reserved for functional scoring')
    if args.co_resident and args.action!='timing':
        p.error('--co-resident is reserved for timing diagnostics')
    if args.action=='compile':
        compile_offline(args.out,header)
    elif args.action=='scores':
        verify(args,grains,header)
    else:
        if args.co_resident:
            bound_shared_vram()
        args.boundary_only=False
        producer.benchmark(args,grains,header,expected_wire)

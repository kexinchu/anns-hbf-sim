"""Remote CPU driver for the two frozen real GPU descriptor fixtures only."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from sector_response_model import Parameters, simulate


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--parameters',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--burst-comparison',action='store_true')
    args=parser.parse_args()
    assert not args.output.exists(),'Use a fresh immutable output file'
    declaration=json.loads(args.parameters.read_text())
    base=Parameters(**declaration['parameters'])
    assert base.mode=='s64'
    result={'scope':'two-query CPU event-model scenario; all endpoint rates assumed; GPU frontend/scoring excluded',
            'assumptions':declaration,'model_sha256':sha(Path(__file__).with_name('sector_response_model.py')),
            'driver_sha256':sha(__file__),'rows':[]}
    for qid in (1793,111):
        path=args.root/'resident8/device_descriptor_interface2_v1'/f'q{qid}_startup.npz'
        data=np.load(path)
        masks={int(key):int(mask) for key,mask in zip(data['pages'],data['masks'])}
        assert len(masks)==len(data['pages'])
        expanded=np.asarray([key*4096+sector*64 for key,mask in sorted(masks.items())
                             for sector in range(64) if mask>>sector&1],dtype=np.uint64)
        assert np.array_equal(expanded,np.sort(data['sector_addresses']))
        assert len(np.unique(expanded))==len(expanded)
        count=len(data['positions'])
        assert count==20000 and len(expanded)<=3*count
        assert np.all(data['record_byte_offsets']%4==0)
        modes=['s64','contiguous_burst'] if args.burst_comparison else ['s64']
        for mode in modes:
            p=replace(base,mode=mode,final_sector_capacity_bytes=192*count)
            if mode=='contiguous_burst':
                assert p.read_burst_supported,'Explicit BCS assumption required'
            start=time.perf_counter()
            record=simulate(masks,p)
            record.update(qid=qid,descriptor_sha256=sha(path),actual_r=count,
                          cpu_simulation_wall_s=time.perf_counter()-start,
                          software_namespace='file<<50 | raw byte address; bank=pagekey%256 is frozen legacy logical mapping')
            result['rows'].append(record)
            print(qid,mode,record['final_sector_ready_us'],flush=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()

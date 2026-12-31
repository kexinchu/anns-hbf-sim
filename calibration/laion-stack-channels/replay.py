"""CPU replay of archived q0 CUDA page frontiers with fixed 16-die OCP topology."""
import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess

ROOT = Path(__file__).resolve().parents[2]
PIN = 'e3ed1b8eb675e1e1cc0ca705b204ab21d5620e8dfe35c0ca156a9b644dd4bd63'
CONFIGS = ((4, 16), (8, 16), (16, 16), (16, 8))
ARMS = ('ivf', 'graph-exact')
PAGE = 4096
spec = importlib.util.spec_from_file_location('physical_q0_replay', ROOT/'calibration/laion-hbf-page-cross-model/replay.py')
archive = importlib.util.module_from_spec(spec)
spec.loader.exec_module(archive)


def grid(channels):
    return [die*channels+ch for ch in range(channels) for die in range(16//channels)]


def physical(page, channels):
    block, rem = divmod(page, 256*16*16)
    row, rem = divmod(rem, 16*16)
    die, rem = divmod(rem, 16*channels)
    bank, ch = divmod(rem, channels)
    return ch, die, bank, block, row


def start_arm(args, arm, channels, frames):
    dies = 16//channels
    base = args.work/arm
    out = base/f'ch{channels}-f{frames}'
    out.mkdir(parents=True, exist_ok=True)
    thermal = out/'16-layer.thermal'
    thermal.write_text('layers 16\nambient_mC 70000\ncapacity_nJ_per_K 100000\n'
                       'vertical_uW_per_K 625000\nsink_uW_per_K 2500000\nsample_ps 100000000\n'
                       'sense_pJ 344064\nprogram_pJ 3276800\nerase_pJ 3000000\nlane_layers '
                       + ' '.join(map(str, grid(channels))) + '\nlayer_power_uW ' + ' '.join(['0']*16) + '\n')
    script = out/'protocol.txt'
    raw = (base/'local.protocol').read_text()
    assert raw.endswith('RD-PHYS\nDRAIN\nQUIT\n')
    script.write_text(raw.removesuffix('RD-PHYS\nDRAIN\nQUIT\n') + 'DRAIN\nFTL\nRET\nRD-PHYS\n' +
                      ''.join(f'THERM {i}\n' for i in range(16)) + 'QUIT\n')
    cmd = [str(args.server),str(base/'corpus.pages'),'--ftl','0',str(dies),'1','2720000','75000000',
           '2000000000','3','--host-channels',str(channels),'--frames',str(frames),'--ocp-single-stack',
           '--retention','86400000000000000','85000','1040','--thermal-profile',str(thermal)]
    env = {k:v for k,v in os.environ.items() if not k.startswith('HBF_')}
    env.update(HBF_FTL_TRACE=str(out/'local.trace'),HBF_PAYLOAD_IMAGE=str(base/'q0.payload.bin'))
    (out/'argv.json').write_text(json.dumps(cmd)+'\n')
    with script.open() as src, (out/'local.stdout').open('w') as dst, (out/'local.stderr').open('w') as err:
        subprocess.run(cmd,stdin=src,stdout=dst,stderr=err,text=True,env=env,check=True,timeout=1800)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--server', type=Path, default=ROOT/'build/hbf-ftl-audit/rolling_page_server-channels-e3ed1b8e')
    parser.add_argument('--closure', type=Path, default=ROOT/'build/hbf-ftl-audit/laion-cuda-physical-verified')
    parser.add_argument('--vectors', type=Path, default=ROOT/'build/laion-ivf/graph-v1')
    parser.add_argument('--work', type=Path, default=ROOT/'build/hbf-ftl-audit/laion-stack-channels')
    parser.add_argument('--result', type=Path, default=Path(__file__).with_name('result.json'))
    parser.add_argument('--jobs', type=int,default=2)
    parser.add_argument('--reuse-traces',action='store_true')
    args = parser.parse_args()
    assert archive.sha(args.server) == PIN
    prepared = {arm:archive.prepare_input(args.closure,args.work/arm,arm) for arm in ARMS}
    if not args.reuse_traces:
        with ThreadPoolExecutor(max_workers=args.jobs) as workers:
            jobs = [workers.submit(start_arm,args,arm,ch,f) for ch,f in CONFIGS for arm in ARMS]
            for job in jobs:
                job.result()
    result = {'server_sha256':PIN,'geometries':{},'source':{}}
    for arm in ARMS:
        source = args.closure/arm
        fixture = json.loads((source/'result.json').read_text())
        q = fixture['profiles']['physical_no_trigger']['records'][0]
        result['source'][arm] = dict(original_index_q0_answer=q['answer'],archive_record=q,
                                     frozen_gpu_wait_ps=fixture['profiles']['physical_no_trigger']['modeled_gpu_wait_ps'][0],
                                     result_sha256=archive.sha(source/'result.json'),
                                     both_queries_rounds_sha256=fixture['resident_rounds']['sha256'],
                                     both_queries_payload_sha256=fixture['payload_sha256'],
                                     q0_pages_sha256=archive.sha(args.work/arm/'corpus.pages'),
                                     q0_payload_sha256=archive.sha(args.work/arm/'q0.payload.bin'))
        query_pair = npy_prefix(args.vectors/'query.npy','<f4',512,2*512*4)
        assert hashlib.sha256(query_pair).hexdigest() == fixture['queries_sha256']
        query = struct.unpack('<512f',query_pair[:512*4])
        truth = list(struct.unpack('<10q',npy_prefix(args.vectors/'truth.npy','<i8',10,80)))
        assert q['answer'] == truth
        result['geometries'][arm] = {f'ch{ch}-f{f}':audit(args.work,arm,ch,f,*prepared[arm],query) for ch,f in CONFIGS}
        geometries = list(result['geometries'][arm].values())
        def fixed_inputs(run):
            return (run['protocol_waits_including_one_ps_per_nonzero_wait'],
                    tuple(r['ordered_page_id_payload_sha256'] for r in run['rounds']))
        assert all(fixed_inputs(run)==fixed_inputs(geometries[0]) for run in geometries)
    assert archive.sha(args.server) == PIN
    args.result.write_text(json.dumps(result,indent=2)+'\n')


def npy_prefix(path, dtype, columns, byte_count):
    """Read a verified little-endian contiguous NPY v1 prefix without CUDA or NumPy."""
    with path.open('rb') as inp:
        assert inp.read(8) == b'\x93NUMPY\x01\x00'
        size = int.from_bytes(inp.read(2),'little')
        desc = ast.literal_eval(inp.read(size).decode())
        assert desc['descr'] == dtype and desc['shape'][1] == columns and not desc['fortran_order']
        data = inp.read(byte_count)
        assert len(data) == byte_count
        return data


def audit(work, arm, channels, frames, rounds, pages, answer, query):
    base = work/arm
    out = base/f'ch{channels}-f{frames}'
    payload = (base/'q0.payload.bin').read_bytes()
    expected = {p:payload[i*PAGE:(i+1)*PAGE] for i,p in enumerate(pages)}
    assert sum(map(len,rounds)) == len(expected)
    assert not (out/'local.stderr').stat().st_size
    returns, maps, temp, round_records, staged, scores = {}, {}, {}, [], {}, []
    wait_ps = now = 0
    with (out/'local.stdout').open() as src:
        for line in src:
            op, *v = line.split()
            if op == 'READY':
                assert int(v[0]) == frames
            elif op == 'MAP':
                p, generation, *coords = map(int,v)
                assert not generation and tuple(coords) == physical(p,channels) and p not in maps
                maps[p] = tuple(coords)
            elif op == 'BEGIN':
                assert int(v[0]) == 0
            elif op == 'WAIT':
                next_tick = int(v[0])
                assert next_tick > now
                wait_ps += next_tick-now
                now = next_tick
            elif op == 'PAGE':
                addr, size, tick = map(int,v[:3])
                page, off = divmod(addr,PAGE)
                raw = bytes.fromhex(v[3])
                assert off == 0 and size == len(raw) == PAGE and raw == expected[page]
                assert page not in staged and page not in returns
                returns[page] = raw
                staged[page] = tick
                for i,vec in enumerate(struct.iter_unpack('<512f', raw)):
                    scores.append((sum((a-b)*(a-b) for a,b in zip(query,vec)), page*2+i))
            elif op == 'READ':
                done, senses, repeated, cross_batch, peak = map(int,v)
                batch = rounds[len(round_records)]
                assert returns.keys() == set(batch) and len(returns) == senses and not repeated and not cross_batch
                assert now <= min(staged[p] for p in batch) <= max(staged[p] for p in batch) <= done and 0<peak<=frames
                digest = hashlib.sha256()
                for p in batch:
                    digest.update(struct.pack('<Q',p))
                    digest.update(returns[p])
                round_records.append(dict(pages=len(batch),start_ps=now,end_ps=done,media_wait_ps=done-now,
                                          peak_frames=peak,ordered_page_id_payload_sha256=digest.hexdigest()))
                now = done
                returns.clear()
            elif op == 'DRAIN':
                assert now == int(v[0])
            elif op == 'FTL':
                assert list(map(int,v)) == [0]*6
            elif op == 'RET':
                assert list(map(int,v)) == [0]*4
            elif op == 'RD-PHYS':
                rd_phys = list(map(int,v))
                assert rd_phys[:3] == [len(pages),0,len(pages)]
            elif op == 'THERM':
                layer, sample, mC, *counts = v
                temp[int(layer)] = (int(sample),float(mC),list(map(int,counts)))
            else:
                raise ValueError(op)
    cpu_ids = [p for _,p in sorted(scores)[:10]]
    assert cpu_ids == answer
    assert not returns and maps.keys() == set(pages) == staged.keys() and len(round_records) == len(rounds)
    layers = [Counter() for _ in range(16)]
    chans = [Counter() for _ in range(channels)]
    issues, completed, sense, media_end, sense_end, cores = {}, {}, {}, {}, {}, {}
    with (out/'local.trace').open() as src:
        for line in src:
            op,*v = line.split()
            if op.startswith('FG-'):
                dest = {'FG-ISSUE':issues,'FG-COMPLETE':completed}[op]
                rid,addr,size,tick = map(int,v)
                assert rid not in dest and addr%PAGE == 0 and size == PAGE
                dest[rid] = (addr//PAGE,tick)
            elif op == 'CORE':
                ch, link, arrival, start, end = map(int,v)
                assert link == 0 and (ch,end) not in cores and arrival <= start < end
                assert end - start == PAGE*1000//16
                cores[(ch,end)] = (arrival,start,end)
            elif op == 'NAND':
                action = v[0]
                tick, rid, ch, die, bank, block, row = map(int,v[1:])
                layer = die*channels+ch
                if action == 'cache-hit':
                    layers[layer]['nand_cache_hit_events'] += 1
                    chans[ch]['nand_cache_hit_events'] += 1
                    continue
                if action == 'sense-issue':
                    coord = (ch,die,bank,block,row)
                    assert coord not in sense
                    sense[coord] = tick
                    layers[layer]['nand_senses'] += 1
                    chans[ch]['nand_senses'] += 1
                elif action == 'sense-media-finish':
                    assert rid not in media_end
                    media_end[rid] = tick
                elif action == 'sense-finish':
                    assert (ch,tick) not in sense_end
                    sense_end[(ch,tick)] = (rid,layer)
                else:
                    raise AssertionError(f'Unexpected device action {action}')
            else:
                raise ValueError(op)
    assert cores.keys() == sense_end.keys() and len(cores) == len(media_end) == len(pages)
    for (ch,tick), (arrival,start,end) in cores.items():
        rid, layer = sense_end[(ch,tick)]
        assert media_end[rid] == arrival
        for counts in (chans[ch],layers[layer]):
            counts['core_transfers'] += 1
            counts['core_busy_ps'] += end-start
            counts['core_queue_ps'] += start-arrival
            counts['core_max_queue_ps'] = max(counts['core_max_queue_ps'],start-arrival)
    for counts in chans+layers:
        counts.update({'nand_programs':0,'nand_erases':0})
        assert counts['nand_senses'] == counts['core_transfers']
    for layer,(sample,mC,counts) in temp.items():
        assert counts == [layers[layer]['nand_senses'],0,0]
        layers[layer].update(thermal_sample_ps=sample,sampled_temperature_mc=mC)
    assert len(temp) == 16 and sense.keys() == set(maps.values())
    assert issues.keys() == completed.keys() and len(issues) == len(pages)
    by_page = {}
    for rid,(p,start) in issues.items():
        pp, end = completed[rid]
        assert p == pp and start <= sense[maps[p]] <= end <= staged[p]
        assert p not in by_page
        by_page[p] = (start,end)
    assert by_page.keys() == set(pages)
    for row,batch in zip(round_records,rounds,strict=True):
        assert row['start_ps'] <= min(by_page[p][0] for p in batch) <= max(staged[p] for p in batch) <= row['end_ps']
        row.update(first_fg_issue_ps=min(by_page[p][0] for p in batch),
                   last_fg_complete_ps=max(by_page[p][1] for p in batch),
                   max_page_hbf_response_ps=max(by_page[p][1]-by_page[p][0] for p in batch))
        row.update(phase_start_to_fg_issue_ps_sum=sum(by_page[p][0]-row['start_ps'] for p in batch),
                   fg_issue_to_fg_complete_ps_sum=sum(by_page[p][1]-by_page[p][0] for p in batch),
                   fg_complete_to_staged_ps_sum=sum(staged[p]-by_page[p][1] for p in batch))
    prefix = {}
    for ch,die,bank,block,row in maps.values():
        key = ch,die,bank,block
        prefix[key] = max(prefix.get(key,0),row+1)
    media_wait = sum(r['media_wait_ps'] for r in round_records)
    assert now == wait_ps+media_wait
    return dict(channels=channels,dies_per_channel=16//channels,frames=frames,
                one_core_per_channel_bytes_per_ns=16,grade=3,layer_by_channel_local_die=grid(channels),
                programmed_sparse_prefix_pages_before_ready=sum(prefix.values()),logical_requests=len(pages),verified_bytes=len(pages)*PAGE,rd_phys=rd_phys,
                round_count=len(rounds),rounds=round_records,query_media_wait_ps=media_wait,
                query_ready_to_final_frozen_wait_ps=now,protocol_waits_including_one_ps_per_nonzero_wait=wait_ps,
                cpu_top10_all_returned_vector_rows=cpu_ids, per_channel=chans,per_layer=layers,
                thermal_profile_sha256=archive.sha(out/'16-layer.thermal'),trace_sha256=archive.sha(out/'local.trace'))


if __name__ == '__main__':
    main()

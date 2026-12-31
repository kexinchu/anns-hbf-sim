"""Independent trace, payload, time and thermal-age accounting for the paired experiment."""
from collections import Counter, defaultdict
import gzip
import hashlib
from pathlib import Path
import sys
import json
import struct

import numpy as np

if __name__ == '__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'laion-retention-transient'))
from continuous import BASE, Continuous, U
from replay import BLOCK_HEIGHT, DAY, ENERGY_PJ, LEAD, NOTICE, height, sha


def audit(args, arm, tag, fixture, configuration, expected_blocks, end):
    strict, lead, extra = configuration
    rounds, pages, truth, _, image = fixture
    root = args.work / arm
    dest = root / tag
    r = json.loads((dest / 'receipt.json').read_text())
    final = r['checkpoints'][-1]
    assert final['time'] == end and not (dest / 'stderr').stat().st_size
    for key, name in [('trace', 'trace'), ('responses', 'responses'), ('protocol', 'commands')]:
        assert r[key+'_sha256'] == sha(dest / name)
    assert r['history_sha256'] == sha(dest/'history')
    assert r['source_sha256'] == image['host_sha256']
    assert r['server_sha256'] == sha(args.server)
    assert r['top10'] == truth and r['query_bytes'] == len(pages)*4096
    starts, commits, notices, origin = {}, {}, {}, set()
    nands = defaultdict(list)
    writes = defaultdict(list)
    physical = Counter()
    heat = []
    for line in (dest/'trace').open():
        event, *row = line.split()
        if event == 'IMAGE-AGE':
            b, tick, age = map(int,row)
            origin.add(tick)
            assert age == (DAY - NOTICE[arm][BLOCK_HEIGHT[b]] - LEAD - extra if b in BLOCK_HEIGHT else 0)
        elif event == 'NAND':
            kind = row[0]
            if kind not in {*ENERGY_PJ, 'erase-finish', 'program-finish'}:
                continue
            t, _, ch, die, bank, blk, page = map(int, row[1:])
            if t <= end:
                coord = (ch, die, bank, blk)
                nands[kind,coord].append((t,page))
                if kind in ENERGY_PJ:
                    h = height(ch,die)
                    physical[h,kind] += 1
                    heat.append((t,h,ENERGY_PJ[kind]))
        elif event in ('RET-DUE', 'START', 'COMMIT'):
            b, mid, tick = map(int, row)
            if tick <= end:
                dest_map = {'RET-DUE':notices,'START':starts,'COMMIT':commits}[event]
                assert b not in dest_map
                dest_map[b] = tick
                if event != 'RET-DUE':
                    assert mid == int(event == 'COMMIT')
        elif event == 'OCP-REPLAY-WRITE':
            b,ch,dlu,size,tick = map(int,row)
            if tick <= end:
                writes[b].append((ch,dlu,size,tick))
    assert len(origin) == 1 and set(starts) == set(commits) == set(expected_blocks)
    assert set(notices) == set(BLOCK_HEIGHT)
    assert final['generation_h7_h6'] == [1,1]
    assert final['ret'] == [2,2,len(commits)-2,0]
    assert len(commits) == final['ftl'][0] == final['ftl'][3]
    counts = [[physical[h,k] for k in ENERGY_PJ] for h in range(8)]
    assert np.sum(counts,axis=0).tolist() == [r['rd'][2],final['ftl'][2],final['ftl'][3]]
    assert r['rd'][0] == len(pages)
    assert len(r['temp']) == 8
    for h, t, _, *ops in r['temp']:
        assert int(t) == end and list(map(int,ops)) == counts[int(h)]

    def coordinates(b):
        return (b%2,(b//32)%4,(b//2)%16,b//32768)

    for b in commits:
        if strict:
            coord = coordinates(b)
            assert [w[:3] for w in writes[b]] == [(b%2,(b+row*128)//2,4096) for row in range(256)]
            assert all(starts[b] <= w[3] < commits[b] for w in writes[b])
            for k in ('program-issue','program-finish'):
                assert [p for _,p in nands[k,coord]] == list(range(256))
            for k in ('erase-issue','erase-finish'):
                assert len(nands[k,coord]) == 1
    if strict:
        assert set(writes) == set(commits) and final['ftl'][1:] == [0,256*len(commits),len(commits),0,0]
    else:
        assert not writes and final['ftl'][1] == final['ftl'][2] == final['ftl'][4]
    payloads = (root/'q0.payload.bin').read_bytes()
    expected_page = {p:payloads[i*4096:(i+1)*4096] for i,p in enumerate(pages)}
    digest = {}
    post = {}
    for line in (dest/'responses').open():
        if line.startswith('PAGE-SHA '):
            _, group, p, _, d = line.split()
            group, p = int(group), int(p)
            if group == 9000:
                assert p not in post
                post[p] = d
            else:
                assert p not in digest.setdefault(group,{})
                digest[group][p] = d
    for i, group in enumerate(rounds):
        d = hashlib.sha256()
        assert set(digest[100+i]) == set(group)
        for p in group:
            raw = expected_page[p]
            assert digest[100+i][p] == hashlib.sha256(raw).hexdigest()
            d.update(struct.pack('<Q',p)); d.update(raw)
        assert d.hexdigest() == r['stage_sha256'][i]

    if strict:
        proof = [b+128*j for b in expected_blocks for j in range(256)]
        # Check every returned row against the independently packed disk-backed
        # mirror, including the (prespecified) bytes outside the LAION corpus.
        with (root/'full').open('rb') as mirror:
            for i,b in enumerate(sorted(image['source_blocks_sha256'])):
                if b in expected_blocks:
                    mirror.seek(i*256*4096)
                    block = mirror.read(256*4096)
                    assert hashlib.sha256(block).hexdigest() == image['source_blocks_sha256'][b]
                    for j in range(256):
                        assert post[b+128*j] == hashlib.sha256(block[j*4096:(j+1)*4096]).hexdigest()
    else:
        proof = [p for p in pages if p-(p//128%256)*128 in expected_blocks]
        for p in proof:
            assert post[p] == hashlib.sha256(expected_page[p]).hexdigest()
    assert set(proof) == set(post) and len(proof) == r['post_verified']
    post_digest = hashlib.sha256(b''.join(bytes.fromhex(post[p]) for p in proof)).hexdigest()
    assert post_digest == r['post_page_sha256_in_offered_order']
    cpoints = [s['time'] for s in r['checkpoints']]
    observations = set(cpoints)|set(notices.values())|set(starts.values())|set(commits.values())
    model = Continuous(heat,125000000,end,observations,'bounded')
    sensed_t = [float(row[2])/1000 for row in r['temp']]
    err = max(abs(model.before[model.at(end)] - sensed_t))
    assert err < 1e-8
    aged = {}
    late = 0
    worst = 0
    for b,h in BLOCK_HEIGHT.items():
        hard = NOTICE[arm][h]+LEAD+extra
        threshold = hard-lead
        n,s,c = notices[b],starts[b],commits[b]
        held_notice = model.crossing(threshold,h,True)
        assert abs(held_notice-n)<=5
        true_notice = model.crossing(threshold,h)
        true_hard = model.crossing(hard,h)
        held_slack = hard-model.val(c,h,True)
        assert n <= true_notice+5
        late += int(held_slack < 0)
        worst = max(worst,-held_slack)
        seen = next((snap for snap in r['checkpoints'] if true_hard <= snap['time'] < c),None)
        if seen:
            assert seen['generation_h7_h6'][0 if h==7 else 1] == 0
        coord = coordinates(b)
        aged[b] = dict(height=h,remaining_85C_ps_at_ready=hard,bounded_notice_ps=n,start_ps=s,
            queue_wait_ps=s-n,publish_ps=c,service_ps=c-s,independent_notice_ps=true_notice,
            reconstructed_bounded_notice_error_ps=n-held_notice,hard_deadline_ps=true_hard,
            physical_wall_slack_ps=true_hard-c,continuous_85C_slack_ps=hard-model.val(c,h),
            bounded_85C_slack_ps=held_slack,post_deadline_pre_publish_checkpoint=seen,
            same_slot_old_erase_issue_ps=nands['erase-issue',coord][0][0] if strict else None,
            same_slot_new_rows_finished_by_hard_deadline=sum(t<=true_hard for t,_ in nands['program-finish',coord]) if strict else None)
    assert final['late'][:2] == [len(commits),late]
    assert abs(final['late'][2]-worst)<5,(arm,tag,final['late'][2],worst)
    durations = [z-a for a,z in r['stage']]
    return dict(trace_pulses=heat,lead_85C_ps=lead,extra_initial_85C_headroom_ps=extra,query_end_ps=r['query_done'],
        total_media_wait_ps=sum(durations),per_round_media_wait_ps=durations,
        frozen_compute_with_ticks_ps=r['query_done']-sum(durations),pages=len(pages),rounds=len(rounds),
        top10=r['top10'],query_bytes=r['query_bytes'],per_round_sha256=r['stage_sha256'],
        full_window_end_ps=end,installation_user_time_origin_ps=next(iter(origin)),
        post_verified_pages=len(post),post_digest_sha256=post_digest,post_finish_ps=r['post_finish_ps'],
        commits=len(commits),committed_source_blocks=sorted(commits),active_at_end=final['ftl'][-1],
        copy_pages=final['ftl'][1],successful_programs=final['ftl'][2],erases=final['ftl'][3],
        copy_physical_senses=final['ftl'][4],foreground_senses=r['rd'][0],
        native_R3_whole_4KiB_writes=sum(map(len,writes.values())),ret=final['ret'],ret_late=final['late'],
        independent_continuous_late_count=sum(x['physical_wall_slack_ps']<0 for x in aged.values()),
        targets=aged,per_layer_sense_program_erase=counts,last_temperature_C=sensed_t,
        peak_observed_at_event_or_sample_C_per_height=np.maximum(model.before,BASE+model.z@U.T).max(axis=0).tolist(),
        sensor_error_C=err,quadrature_8_vs_16_max_abs_age_ps=model.roundoff_ps,
        trace_sha256=r['trace_sha256'],command_sha256=r['protocol_sha256'],response_sha256=r['responses_sha256'],
        profile_sha256=r['thermal_sha256'],history_sha256=r['history_sha256'])


def verify_archive(folder):
    result = json.loads((folder/'comparison.json').read_text())
    dataset = folder/'heat-events.json.gz'
    assert sha(dataset) == result['heat_event_archive_sha256']
    events = json.loads(gzip.decompress(dataset.read_bytes()))
    cases = 0
    for arm, suite in result['cases'].items():
        for tag, case in suite.items():
            targets = case['targets'].values()
            obs = {v[key] for v in targets for key in ('bounded_notice_ps','start_ps','publish_ps')}
            model = Continuous(events[arm][tag],125000000,case['full_window_end_ps'],obs,'bounded')
            for v in targets:
                hard = v['remaining_85C_ps_at_ready']
                h = v['height']
                assert model.crossing(hard,h) == v['hard_deadline_ps']
                assert abs(model.crossing(hard-case['lead_85C_ps'],h,True) - v['bounded_notice_ps']) <= 5
                for held,key in [(False,'continuous_85C_slack_ps'),(True,'bounded_85C_slack_ps')]:
                    assert abs(hard-model.val(v['publish_ps'],h,held)-v[key])<.01
            assert np.max(np.abs(model.before[-1]-case['last_temperature_C']))<1e-8
            cases += 1
    print(f'{cases} archived workload thermal traces verified')


if __name__ == '__main__':
    verify_archive(Path(__file__).resolve().parent)

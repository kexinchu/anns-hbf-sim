"""Check a full GPU mailbox round trip against the frozen or stable schedule."""
import argparse
import hashlib
import json
import numpy as np
from pathlib import Path
from ledger import ROOT,H,E38,check_run,rows,digest,check_case,N


def sample_image(raw, img, starts):
    """Inspect source pages at fixed SQ positions. GPU payload is not exported."""
    sq = np.memmap(raw / 'consumed.bin', '<u4', 'r').reshape(N, 4)
    rowfile = Path(img['layout_run']) / 'raw/rows.i32'
    assert digest(rowfile) == img['rows_sha256']
    ids = np.memmap(rowfile, '<i4', 'r').reshape(-1, 4)
    stored = Path(img['canonical_source'])
    assert stored.stat().st_size == 30_000_000 * 1024
    valid = nonvalid = 0
    sample = hashlib.sha256()
    with Path(img['path']).open('rb') as media, stored.open('rb') as canonical:
        for epoch, (lo, hi) in enumerate(zip(starts[:-1], starts[1:], strict=True), 1):
            for pos in (lo, (lo + hi) // 2, hi - 1):
                addr, dest, tag, e = map(int, sq[pos])
                page = (addr // 64) * 16 + (tag & 15)
                assert e == epoch and 0 <= page < len(ids)
                media.seek(page * 4096)
                payload = media.read(4096)
                assert len(payload) == 4096
                sample.update(sq[pos].tobytes())
                sample.update(payload)
                for j, row in enumerate(ids[page]):
                    if row < 0:
                        nonvalid += 1
                        continue
                    assert row < 30_000_000
                    canonical.seek(int(row) * 1024)
                    assert payload[j*1024:j*1024+1024] == canonical.read(1024), (pos, page, j)
                    valid += 1
    assert valid + nonvalid == 384
    return dict(pages=96, confirmed_canonical_rows=valid, padding_skipped=nonvalid,
                sampled_command_and_media_sha256=sample.hexdigest())

def main(run):
    m=check_run(run)
    assert m['environment']['resource']=='gpu' and not m['environment']['processes']
    raw=run/'raw'
    rec=json.loads((raw/'live.json').read_text())
    rep=rec['rep']
    assert rep in (0,1)
    assert rec['cuda_graph_launches']==1 and rec['error']==rec['controller']==0
    assert rec['ctrl']==[N,N,0,0,31,32,31,32,32,31,32]
    stable='--stable' in m['command'].split()
    assert rec.get('frozen',True) is (not stable)
    inputs=H.parent/'gpu'/('device-001/production.npz' if stable else 'reference-001/inputs.npz')
    device=H.parent/'gpu'/('stable-001' if stable else 'device-001')
    assert rec['input_sha256']==digest(inputs)
    assert rec['expected_sq_sha256']==digest(device/f'commands{rep}.bin')
    fees=H.parent/'results/price-stable-001/raw/resident/fees.csv' if stable else E38/'input-001/raw/fees.csv'
    assert rec['fees_sha256']==digest(fees)
    bill=rows(fees)[32*rep:32*rep+32]
    assert rec['completions']==[f['pages'] for f in bill]==np.diff(rec['starts']).tolist()
    prev=H.parent/f'results/stable-001/raw/plane-2-r{rep}' if stable else E38/f'matrix-001/raw/plane-2-r{rep}'
    s=json.loads((raw/'stats.json').read_text())
    old=json.loads((prev/'stats.json').read_text())
    extra={}
    if stable:
        with np.load(inputs) as z:
            assert set(z.files)=={'rank','sizes','start'}
        assert not old.pop('live_bridge')
        assert set(s)-set(old)=={'live_bridge'}
        assert digest(raw/'ack.u32')==digest(prev/'ack.u32')
        assert digest(raw/'bells.csv')==digest(prev/'bells.csv')
        assert digest(fees)==digest(prev.parent/'input/fees.csv')
        extra['stable']=dict(same_ack=True,same_bells=True,input_has_ties=False)
    assert s['gpu_sq'] and s['live_bridge'] and all(s[k]==v for k,v in old.items())
    assert (prev/'groups.csv').read_bytes()==(raw/'groups.csv').read_bytes()
    peak=json.loads((H/'E038-001.json').read_text())['maxima'][rep]
    audited=check_case(raw,s,bill,rep,0,2,{int(k):v for k,v in peak.items()},stable=stable)
    if '--payload' in m['command']:
        media=json.loads((raw/'media.json').read_text())
        pay=json.loads((raw/'payload.json').read_text())
        for filename,h in media['inputs'].items():
            assert digest(ROOT/filename)==h,filename
        img=media['image']
        assert img==json.loads(Path('/data/anns-hbf-e036/image-001/complete.json').read_text())
        assert img['bytes']==38400000000==Path(img['path']).stat().st_size
        extra['media_sample'] = sample_image(raw, img, rec['starts'])
        expected=json.loads((H/('stable-001.json' if stable else 'source-001.json')).read_text())['passes'][rep]
        assert pay['gpu_score_epochs']==[31,32]
        assert pay['device_pages']==rec['completions']
        assert pay['slots_bytes']==4*2**30 and pay['peak_bytes']<=7*2**30
        assert pay['payload_bytes']==N*4096 and pay['host_ring_bytes']==20000*4096
        keys=np.load(raw/'keys.npy')
        assert keys.shape==(16,64,10) and keys.dtype=='<u8'
        assert keys.size==pay['ordered_keys']==10240
        assert hashlib.sha256(keys.tobytes()).hexdigest()==pay['ordered_sha256']==expected['ordered_answers_sha256']
        cfg=json.loads((E38.parent/'input/contract.json').read_text())
        truth=np.load(ROOT/cfg['truth'])[256:1280]
        with np.load(Path(cfg['source_tree'])/'experiments/E036_locality-service/results/host-rangescore-001/raw/answers.npz') as oldkeys:
            assert all(np.array_equal(keys[i],oldkeys[f'plain{16*rep+i:02}']) for i in range(16))
        hits=sum(len(set(v.astype('u4'))&set(t)) for v,t in zip(keys.reshape(1024,10),truth,strict=True))
        assert hits==9742==pay['hits']
        extra['payload']=pay
    print(json.dumps(dict(run=run.name,manifest_sha256=digest(run/'run.json'),cuda_graph_launches=1,**extra,
        group_ledgers_identical=32,same_stat_fields=len(old),audited=audited),indent=2))

if __name__=='__main__':
    if not __debug__:
        raise SystemExit('requires assertions')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run',type=Path)
    main(ap.parse_args().run.resolve())

"""Remote-only supplemental snapshots. Never overwrite archives or originals."""
import argparse, hashlib, json, os, pathlib, shutil, socket, subprocess, time

P = pathlib.Path
p = argparse.ArgumentParser()
p.add_argument('--destination', required=True)
p.add_argument('--compress-npz', action='store_true')
p.add_argument('--resume', action='store_true')
p.add_argument('sources', nargs='+')
a = p.parse_args()
assert socket.gethostname().split('.')[0] == 'cloudsys01'
scratch = P('/dev/shm/hbf-nav-budget2g-kec23008-20261203')
home = P('/home/kec23008/hbf-nav-budget2g-2026-12-03')
dest = P(a.destination)
assert dest.parent == home.parent and dest.name.startswith('hbf-nav-budget2g-persistent-')
dest.mkdir(exist_ok=a.resume)
records = []
if a.resume:
    previous = json.loads((dest / 'manifest.json').read_text())
    assert not previous['complete']
    shutil.copy2(dest / 'manifest.json', dest / 'manifest.before-resume.json')
    records = [json.loads(line) for line in (dest / 'journal.jsonl').read_text().splitlines()]
done = {row['source']: row for row in records}
status = {'complete': False, 'started': time.time(), 'originals_retained': True}

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(16 << 20), b''):
            h.update(block)
    return h.hexdigest()

try:
    for source in a.sources:
        source = P(source)
        assert source.is_relative_to(scratch) or source.is_relative_to(home)
        if source.is_dir() and source.is_relative_to(scratch):
            completion_path = source / 'summary.json'
            if not completion_path.exists():
                completion_path = source / 'complete.json'
            manifest = json.loads(completion_path.read_text())
            assert manifest['complete'], str(source)
            if 'summary' in manifest:
                assert json.loads(P(manifest['summary']).read_text())['complete']
        files = [source] if source.is_file() else sorted(source.rglob('*'))
        for src in files:
            if not src.is_file() or src.is_symlink() or '__pycache__' in src.parts:
                continue
            if str(src) in done:
                prior = done[str(src)]
                assert src.stat().st_size == prior['source_bytes']
                assert digest(src) == prior['source_sha256']
                assert digest(P(prior['archive_path'])) == prior['archive_sha256']
                continue
            before = src.stat()
            assert shutil.disk_usage(dest).free > before.st_size + (8 << 30)
            rel = ('scratch/' + str(src.relative_to(scratch))) if src.is_relative_to(scratch) else ('home-source/' + str(src.relative_to(home)))
            compressed = a.compress_npz and src.suffix == '.npz'
            dst = dest / (rel + ('.zst' if compressed else ''))
            dst.parent.mkdir(parents=True, exist_ok=True)
            assert not dst.exists()
            tmp = dst.with_name(dst.name + '.partial')
            original = digest(src)
            if compressed:
                subprocess.run(['zstd', '-q', '-T1', '-3', str(src), '-o', str(tmp)], check=True)
                dec = subprocess.Popen(['zstd', '-q', '-dc', str(tmp)], stdout=subprocess.PIPE)
                restored = hashlib.sha256(); restored_bytes = 0
                for block in iter(lambda: dec.stdout.read(16 << 20), b''):
                    restored.update(block); restored_bytes += len(block)
                assert dec.wait() == 0 and restored.hexdigest() == original and restored_bytes == before.st_size
            else:
                with src.open('rb') as inf, tmp.open('xb') as outf:
                    shutil.copyfileobj(inf, outf, 16 << 20)
                    outf.flush()
                    os.fsync(outf.fileno())
                assert original == digest(tmp)
            stored_digest = digest(tmp)
            with tmp.open('rb+') as f:
                os.fsync(f.fileno())
            after = src.stat()
            assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
            tmp.rename(dst)
            record = dict(source=str(src), archive_path=str(dst), source_bytes=before.st_size,
                          source_sha256=original, archive_sha256=stored_digest,
                          archive_bytes=dst.stat().st_size,
                          compression='zstd3_single_thread' if compressed else 'none',
                          restore_relative=rel, roundtrip_verified=True)
            records.append(record)
            with (dest / 'journal.jsonl').open('a') as f:
                f.write(json.dumps(record) + '\n')
                f.flush()
                os.fsync(f.fileno())
    status['complete'] = True
except Exception as exc:
    status['error'] = repr(exc)
    raise
finally:
    status.update(finished=time.time(), files=records, file_count=len(records))
    (dest / 'manifest.json').write_text(json.dumps(status, indent=2))
    print(json.dumps({k: v for k, v in status.items() if k != 'files'}), flush=True)

"""Verify archived cross-platform evidence; never a current hardware verdict."""
import hashlib,json,pathlib,tarfile
ROOT=pathlib.Path(__file__).resolve().parents[1]
P=ROOT/'calibration/haven-fullcheck-v1'
report=json.loads((P/'linux-exact-diff.json').read_text())
assert report['performance_ready'] is False and len(report['exact_pairs'])==123
seen=set()
with tarfile.open(P/'linux-raw.tar.gz','r:gz') as archive:
 for item in report['exact_pairs']:
  path=item['linux'];assert path not in seen;seen.add(path)
  member=archive.getmember(path);assert member.isfile()
  raw=archive.extractfile(member).read();expected=(ROOT/item['reference']).read_bytes()
  assert raw==expected and hashlib.sha256(raw).hexdigest()==item['sha256']
 actual={m.name for m in archive.getmembers() if m.isfile() and m.name.endswith(('.jsonl','.stderr','.status.json'))}
 assert actual==seen
assert sum(x.endswith('.jsonl') for x in seen)==41
assert 'fsanitize=address,undefined' in (P/'linux-provenance.txt').read_text()
assert len(json.loads((P/'local-overlay.json').read_text()))==99
assert json.loads((P/'local-overlay.json').read_text())==json.loads((P/'linux-overlay.json').read_text())
print('PASS: 123 archived Linux/native byte comparisons, exact trace inventory, 99 source files')

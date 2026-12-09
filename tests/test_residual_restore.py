"""Integrity and overwrite boundaries for the residual Release downloader."""
import hashlib
import importlib.util
import io
import tarfile
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location('fetch_residual', Path(__file__).resolve().parents[1] / 'scripts/curation/fetch_residual_evidence.py')
fetch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch)


class RestoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.archive = self.root / 'input.tar.gz'
        self.output = self.root / 'out'
        self.content = b'historical evidence\n'
        self.manifest = {'files': [{'path': 'evidence/record.txt', 'bytes': len(self.content), 'sha256': hashlib.sha256(self.content).hexdigest(), 'mode': 0o644}], 'links': [{'path': 'control/record.txt', 'target': 'evidence/record.txt'}]}
        self.pack([('evidence/record.txt', self.content)])

    def pack(self, members):
        with tarfile.open(self.archive, 'w:gz') as archive:
            for name, data in members:
                member = tarfile.TarInfo(name)
                if data is None:
                    member.type = tarfile.SYMTYPE
                    member.linkname = '/tmp/unsafe'
                    archive.addfile(member)
                else:
                    member.size = len(data)
                    archive.addfile(member, io.BytesIO(data))
        self.manifest.update(bytes=self.archive.stat().st_size, sha256=fetch.sha256(self.archive))

    def assert_rejected(self):
        with self.assertRaises(ValueError):
            fetch.restore(self.manifest, self.archive, self.output)
        self.assertFalse(self.output.exists())

    def test_success_with_resolved_link(self):
        result = fetch.restore(self.manifest, self.archive, self.output)
        self.assertEqual(result['files'], 1)
        self.assertEqual(result['links'], 1)
        self.assertEqual((self.output / 'control/record.txt').read_bytes(), self.content)

    def test_existing_output_untouched(self):
        self.output.mkdir()
        sentinel = self.output / 'keep'
        sentinel.write_text('original')
        with self.assertRaises(ValueError):
            fetch.restore(self.manifest, self.archive, self.output)
        self.assertEqual(sentinel.read_text(), 'original')

    def test_archive_hash_mismatch(self):
        self.manifest['sha256'] = '0' * 64
        self.assert_rejected()

    def test_member_hash_mismatch(self):
        self.manifest['files'][0]['sha256'] = '0' * 64
        self.assert_rejected()

    def test_missing_member(self):
        self.pack([])
        self.assert_rejected()

    def test_duplicate_member(self):
        self.pack([('evidence/record.txt', self.content)] * 2)
        self.assert_rejected()

    def test_unexpected_member(self):
        self.pack([('other', self.content)])
        self.assert_rejected()

    def test_symlink_archive_member(self):
        self.pack([('evidence/record.txt', None)])
        self.assert_rejected()

    def test_traversal_in_manifest(self):
        self.manifest['files'][0]['path'] = '../escape'
        self.assert_rejected()

    def test_missing_link_target(self):
        self.manifest['links'][0]['target'] = 'missing'
        self.assert_rejected()

    def test_link_parent_conflict(self):
        self.manifest['links'][0]['path'] = 'evidence/record.txt/child'
        self.assert_rejected()


if __name__ == '__main__':
    unittest.main()

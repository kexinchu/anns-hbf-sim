"""Regression checks against recorded ledgers. Mutations only touch a temporary copy."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from check_schedule import COLUMNS, HERE, check


MATRIX = HERE.parent / 'results/matrix-001/raw'


class ScheduleChecks(unittest.TestCase):
    def test_all_ledgers(self):
        reference = json.loads((HERE / 'historical.json').read_bytes())['ledger']
        for mode in ('plane', 'bank'):
            for tr in (2, 3, 4):
                for rep in (0, 1):
                    name = f'{mode}-{tr}-r{rep}'
                    with self.subTest(name=name):
                        actual = check(rep, MATRIX / name / 'groups.csv')
                        old = reference[rep]
                        self.assertTrue(actual['stats_checked'])
                        for key in ('front', 'pre', 'score_free', 'post'):
                            self.assertEqual(actual['ticks'][key], old['ticks'][key])
                        diff = sum(actual['ticks'][key] - old['ticks'][key]
                                   for key in ('wait', 'score_penalty'))
                        self.assertEqual(diff, actual['wall_ticks'] - old['wall_ticks'])

    def test_reject_inconsistent_ledgers(self):
        with TemporaryDirectory() as work:
            target = Path(work) / 'groups.csv'
            for mode in ('plane', 'bank'):
                for rep in (0, 1):
                    original = MATRIX / f'{mode}-2-r{rep}' / 'groups.csv'
                    with self.assertRaises(ValueError):
                        check(1-rep, original)
                    with original.open(newline='') as stream:
                        rows = list(csv.DictReader(stream))
                    changes = dict(admit=1, front=1, publish=-1, first=-1, pages=-1,
                                   last=int(rows[0]['ready']), ready=1, start=1, core=1,
                                   done=1, end=1, wait=1, overlap=32, slots=1, live=20001)
                    for field, delta in changes.items():
                        with self.subTest(mode=mode, rep=rep, field=field):
                            changed = rows[0] | {field: int(rows[0][field]) + delta}
                            with target.open('w', newline='') as stream:
                                writer = csv.DictWriter(stream, fieldnames=COLUMNS)
                                writer.writeheader()
                                writer.writerows([changed, *rows[1:]])
                            with self.assertRaises(ValueError):
                                check(rep, target)


if __name__ == '__main__':
    unittest.main()

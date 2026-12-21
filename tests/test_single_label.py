"""CPU-only checks for the single-label sampling protocol and runner interface."""
from collections import Counter
import contextlib
import csv
import io
from pathlib import Path
import tempfile
import unittest

from experiments.category_sft.common import load, read_rows, save, sha256
from experiments.category_sft.run import plan
from experiments.category_sft.single_label import CATEGORIES, GREEDY, build_arms, main


VALIDATION = [{'problem_id': 'held-out'}]


def example_rows():
    return [dict(problem_id=f'{j}-{i:02d}', primary_category=category,
                 prompt='question', response='answer', overlap_count=2 if i == n else 1)
            for j, category in enumerate(CATEGORIES)
            for n in [9 if category == GREEDY else 15]
            for i in range(n + 1)]


class SingleLabelTests(unittest.TestCase):
    def test_selection_repeat_and_balanced_mix(self):
        rows = example_rows()
        arms = build_arms(rows, VALIDATION, 17, rows_per_arm=13)
        self.assertEqual(arms, build_arms(rows[::-1], VALIDATION, 17, rows_per_arm=13))
        eligible = {r['problem_id'] for r in rows if r['overlap_count'] == 1}
        self.assertEqual(len(arms), 11)
        for name, arm in arms.items():
            ids = [row['problem_id'] for row in arm]
            self.assertEqual(ids, sorted(ids))
            self.assertTrue(set(ids) <= eligible)
            self.assertEqual(len(ids), 13)
            if name == 'only_' + GREEDY:
                self.assertEqual(len(set(ids)), 9)
                repeated = {x for x, n in Counter(ids).items() if n == 2}
                self.assertEqual(repeated, {'3-00', '3-01', '3-02', '3-07'})
            else:
                self.assertEqual(len(set(ids)), 13)
        self.assertEqual([r['problem_id'] for r in arms['balanced_mix_10']],
                         ['0-08', '1-11', '2-02', '2-12', '3-06', '3-08', '4-01',
                          '4-12', '5-01', '6-00', '7-05', '8-07', '9-12'])
        for row in arms['balanced_mix_10']:
            self.assertIn(row, arms['only_' + row['primary_category']])

    def test_full_source_and_validation_checked_before_filter(self):
        rows = example_rows()
        excluded = rows[-1]
        for source, valid in [(rows, []), (rows, VALIDATION * 2), (rows, [excluded]),
                              (rows + [excluded], VALIDATION)]:
            with self.assertRaises(ValueError):
                build_arms(source, valid, 17, rows_per_arm=13)

    def test_only_greedy_can_repeat_and_never_twice(self):
        rows = example_rows()
        for category, capacity in [(GREEDY, 6), ('dynamic_programming', 12)]:
            reduced = [r for r in rows if r['primary_category'] != category]
            reduced += [r for r in rows if r['primary_category'] == category][:capacity]
            with self.assertRaisesRegex(ValueError, 'Insufficient'):
                build_arms(reduced, VALIDATION, 17, rows_per_arm=13)

    def test_reject_bad_annotations(self):
        rows = example_rows()
        first = rows[0]
        for labels in [rows + [first], rows + [dict(first, problem_id='unknown')],
                       [dict(first, primary_category=GREEDY)] + rows[1:],
                       [dict(first, overlap_count=2)] + rows[1:]]:
            with self.assertRaises(ValueError):
                build_arms(rows, VALIDATION, 17, labels, 13)
        for count in (None, True, 'bad', -1):
            with self.assertRaises(ValueError):
                build_arms([dict(first, overlap_count=count)] + rows[1:], VALIDATION, 17, rows_per_arm=13)

    def test_single_id_csv_manifest_and_job_plan(self):
        rows = example_rows()
        expected = build_arms(rows, VALIDATION, 17, rows_per_arm=13)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            out = root / 'prepared'
            save(root / 'source.json', [{k: v for k, v in r.items() if k != 'overlap_count'} for r in rows])
            save(root / 'valid.json', VALIDATION)
            labels = root / 'labels.csv'
            with labels.open('w', encoding='utf-8-sig', newline='') as handle:
                writer = csv.DictWriter(handle, ('problem_id', 'primary_category', 'overlap_count'),
                                        extrasaction='ignore')
                writer.writeheader()
                writer.writerows(r for r in reversed(rows) if r['overlap_count'] == 1)
            args = ['--source', str(root / 'source.json'), '--validation', str(root / 'valid.json'),
                    '--labels', str(labels), '--output-dir', str(out), '--seed', '17', '--rows-per-arm', '13']
            with contextlib.redirect_stdout(io.StringIO()):
                main(args)
            with self.assertRaises(FileExistsError):
                main(args)
            manifest = load(out / 'manifest.json')
            self.assertEqual(manifest['labels_sha256'], sha256(labels))
            for name, record in manifest['arms'].items():
                path = out / record['path']
                self.assertEqual(read_rows(path), expected[name])
                self.assertEqual(record['sha256'], sha256(path))
                self.assertEqual(record['rows'], 13)
            self.assertEqual(manifest['arms']['only_' + GREEDY]['unique_ids'], 9)
            model = root / 'model'
            save(model / 'config.json', {})
            save(root / 'main_test/arc_challenge.jsonl', {})
            config = dict(data_root=str(root), evaluation=dict(tasks=['arc_challenge']),
                          models=dict(example=dict(path=str(model), prompt_mode='native', learning_rate=2e-5)))
            jobs = plan(config, out / 'manifest.json', root / 'runs', [1, 2, 3], 2, '01 Jan 2000')
            self.assertEqual(len(jobs), 33)
            self.assertTrue(all(job['train'] and job['evaluate'] for job in jobs))

"""Exercise the single-label summary on synthetic, receipt-checked metrics."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from experiments.category_sft.common import save, sha256
from experiments.category_sft.summarize_single_label import MIX, SINGLES, main, read_scores, summarize
from experiments.category_sft.validation import TASKS


def metrics(points, **overrides):
    result = dict(completed_at='done', seed=17, scoreable_dataset_names=list(TASKS))
    for task, (section, _, _) in TASKS.items():
        key = 'pass_at_1' if task in ('humaneval', 'mbpp_plus', 'mbpp_simple') else 'accuracy'
        correct = overrides.get(task, points)
        result.setdefault(section, {})[task] = {'n': 100, 'correct': correct, key: correct / 100}
    return result


def write_eval(folder, result):
    path = folder / 'metrics.json'
    save(path, result)
    save(folder / 'verified_complete.json', {'metrics.json': sha256(path)})


class SingleLabelSummaryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_groups_and_equal_task_weight(self):
        folder = self.root / 'eval'
        write_eval(folder, metrics(0, arc_challenge=100, scienceqa=50, legalbench=30,
                                   gsm8k=75, humaneval=60, mbpp_plus=30))
        scores = read_scores(folder, 17, {})
        for key, expected in {'QA5': .36, 'QA3': .1, 'Math3': .25,
                              'Code3': .3, 'Overall11': 3.45 / 11}.items():
            self.assertAlmostEqual(scores[key], expected)

    def test_cli_separate_baselines_and_mix_excluded_from_mean(self):
        cfg = {'models': {'a': {}, 'b': {}}}
        save(self.root / 'config.json', cfg)
        for model, baseline in [('a', 20), ('b', 80)]:
            write_eval(self.root / 'baselines' / model / 'base/base/eval', metrics(baseline))
            for seed in (2, 4, 6):
                root = self.root / model / f'run_{seed}'
                for idx, arm in enumerate(SINGLES):
                    write_eval(root / arm / 'eval', metrics(2 * idx + seed))
                write_eval(root / MIX / 'eval', metrics(90))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            main(['--output-dir', str(self.root), '--base-dir', str(self.root / 'baselines'),
                  '--config', str(self.root / 'config.json'), '--seeds', '2', '4', '6', '--eval-seed', '17'])
        models = json.loads(out.getvalue())['models']
        self.assertEqual(set(models), {'a', 'b'})
        for model, baseline in [('a', 20), ('b', 80)]:
            arms = models[model]['arms']
            self.assertEqual(len(arms), 11)
            self.assertAlmostEqual(arms[MIX]['mean']['delta_pp']['QA5'], 90 - baseline)
            first = arms[SINGLES[0]]
            self.assertEqual(first['by_seed']['6']['scores']['humaneval'], .06)
            self.assertAlmostEqual(first['mean']['delta_pp']['Math3'], 4 - baseline)
            singles = models[model]['single_category_mean']
            self.assertAlmostEqual(singles['by_seed']['2']['scores']['Code3'], .11)
            self.assertAlmostEqual(singles['mean']['delta_pp']['Overall11'], 13 - baseline)

    def test_reject_incomplete_or_inconsistent_evaluations(self):
        folder = self.root / 'eval'
        with self.assertRaises(FileNotFoundError):
            read_scores(folder, 17, {})
        write_eval(folder, metrics(50))
        with self.assertRaisesRegex(ValueError, 'evaluation seed'):
            read_scores(folder, 19, {})
        with self.assertRaisesRegex(ValueError, 'number of scored'):
            read_scores(folder, 17, {'arc_challenge': 1})
        save(folder / 'metrics.json', metrics(99))
        with self.assertRaisesRegex(ValueError, 'digest'):
            read_scores(folder, 17, {})
        wrong = metrics(50)
        wrong['main']['humaneval']['pass_at_1'] = .9
        missing = metrics(50)
        del missing['diagnostic']['scienceqa']
        for invalid in [wrong, missing, dict(metrics(50), limit=1), dict(metrics(50), completed_at=None)]:
            write_eval(folder, invalid)
            with self.assertRaises(ValueError):
                read_scores(folder, 17, {})

    def test_duplicate_seeds_and_missing_arm(self):
        config = {'models': {'a': {}}}
        with self.assertRaisesRegex(ValueError, 'distinct'):
            summarize(config, self.root, [2, 2, 3], 17)
        write_eval(self.root / 'a/base/base/eval', metrics(50))
        with self.assertRaisesRegex(FileNotFoundError, SINGLES[0]):
            summarize(config, self.root, [2, 3, 4], 17)

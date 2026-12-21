"""Plan the complete single-label grid on CPU with synthetic inputs."""
from pathlib import Path
import tempfile
import unittest

from experiments.category_sft.common import REPO_ROOT, load, save, sha256
from experiments.category_sft.run import plan
from experiments.category_sft.single_label import CATEGORIES
from experiments.category_sft.validation import TASKS


class SingleLabelConfigTests(unittest.TestCase):
    def test_example_plan(self):
        config = load(REPO_ROOT / 'configs/single_label_run.example.json')
        models = {'qwen25_7bin', 'qwen3_4bin', 'qwen15_7bchat',
                  'llama31_8bin', 'llama32_3bin', 'gemma2_9bin'}
        self.assertEqual(set(config['models']), models)
        self.assertIs(config['torchrun'], True)
        seeds, date = (3, 5, 7), '01 Jan 2000'
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            for key, model in config['models'].items():
                self.assertIs(model['pin_template_date'], key == 'llama32_3bin')
                model['path'] = str(root / key)
                save(root / key / 'config.json', {'model_type': 'test'})
            config['data_root'] = str(root / 'data')
            for _, path, _ in TASKS.values():
                save(root / 'data' / path, {})
            arms = {}
            for arm in ['only_' + c for c in CATEGORIES] + ['balanced_mix_10']:
                source = root / (arm + '.jsonl')
                save(source, {})
                arms[arm] = dict(path=source.name, sha256=sha256(source))
            save(root / 'manifest.json', {'arms': arms})
            jobs = plan(config, root / 'manifest.json', root / 'out', seeds, 13, date, True)
            self.assertFalse((root / 'out').exists())

        expected = {(m, f'run_{s}', a) for m in models for s in seeds for a in arms}
        expected.update((m, 'base', 'base') for m in models)
        self.assertEqual(len(jobs), 6 * 11 * 3 + 6)
        for job in jobs:
            model, run, arm = Path(job['root']).relative_to(root / 'out').parts
            expected.remove((model, run, arm))
            train, evaluate = job['train'], job['evaluate']
            self.assertEqual(set(job['tasks']), set(TASKS))
            self.assertEqual(evaluate[evaluate.index('--seed') + 1], '13')
            self.assertEqual('--adapter-path' in evaluate, arm != 'base')
            if arm == 'base':
                self.assertIsNone(train)
            else:
                self.assertEqual(train[1:8], ['-m', 'torch.distributed.run', '--standalone',
                                 '--nproc_per_node=1', '--module', 'experiments.category_sft.entry', 'train'])
                self.assertEqual(train[train.index('--seed') + 1], run.split('_')[1])
            for command in (evaluate, train):
                if command is None:
                    continue
                if model == 'llama32_3bin':
                    self.assertNotIn('--native-template-date', command)
                    self.assertEqual(command[command.index('--template-date') + 1], date)
                else:
                    self.assertNotIn('--template-date', command)
                    self.assertIn('--native-template-date', command)
        self.assertFalse(expected)

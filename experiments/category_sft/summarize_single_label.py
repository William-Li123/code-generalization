"""Summarize verified single-label evaluations without loading models or predictions."""
import argparse
import hashlib
import json
import math
from statistics import fmean

from .common import external, load
from .run import safe_name
from .single_label import CATEGORIES
from .validation import TASKS, result_section


SINGLES = tuple('only_' + category for category in CATEGORIES)
MIX = 'balanced_mix_10'
GROUPS = {
    'QA5': ('arc_challenge', 'scienceqa', 'legalbench', 'finqa', 'medcalc'),
    'QA3': ('legalbench', 'finqa', 'medcalc'),
    'Math3': ('gsm8k', 'math500_medium', 'math500_high_level'),
    'Code3': ('humaneval', 'mbpp_plus', 'mbpp_simple'),
    'Overall11': tuple(TASKS),
}


def read_scores(folder, eval_seed, counts):
    """Verify the exact metrics bytes covered by the runner's completion receipt."""
    receipt = load(folder / 'verified_complete.json')
    raw = (folder / 'metrics.json').read_bytes()
    if receipt.get('metrics.json') != hashlib.sha256(raw).hexdigest():
        raise ValueError(f'{folder}: missing or incorrect metrics digest')
    metrics = json.loads(raw)
    if metrics.get('seed') != eval_seed:
        raise ValueError(f'{folder}: unexpected evaluation seed')
    if (not metrics.get('completed_at') or metrics.get('limit', 0) != 0
            or sorted(metrics.get('scoreable_dataset_names', [])) != sorted(TASKS)):
        raise ValueError(f'{folder}: expected a complete 11-task evaluation')
    scores = {}
    for task in TASKS:
        record = result_section(metrics, task)
        n, correct = record.get('n'), record.get('correct')
        score = record.get('pass_at_1', record.get('accuracy'))
        if (type(n) is not int or n <= 0 or type(correct) is not int or not 0 <= correct <= n
                or type(score) not in (float, int) or not 0 <= score <= 1
                or not math.isclose(score, correct / n, abs_tol=1e-12)):
            raise ValueError(f'{folder}: invalid counts or score for {task}')
        if counts.setdefault(task, n) != n:
            raise ValueError(f'{folder}: inconsistent number of scored examples for {task}')
        scores[task] = score
    for name, tasks in GROUPS.items():
        scores[name] = fmean(scores[t] for t in tasks)
    return scores


def average(rows):
    rows = list(rows)
    return {key: fmean(row[key] for row in rows) for key in rows[0]}


def compare(by_seed, base):
    def record(scores):
        return dict(scores=scores, delta_pp={k: 100 * (v - base[k]) for k, v in scores.items()})

    return dict(by_seed={str(seed): record(scores) for seed, scores in by_seed.items()},
                mean=record(average(by_seed.values())))


def summarize(config, output_dir, seeds, eval_seed, base_dir=None):
    if len(seeds) != 3 or len(set(seeds)) != 3:
        raise ValueError('Provide three distinct training seeds')
    if not isinstance(config.get('models'), dict) or not config['models']:
        raise ValueError('No models configured')
    output = external(output_dir)
    baselines = external(base_dir) if base_dir is not None else output
    models = {}
    counts = {}
    for model in config['models']:
        safe_name(model)
        base = read_scores(baselines / model / 'base' / 'base' / 'eval', eval_seed, counts)
        arms = {}
        for arm in (*SINGLES, MIX):
            rows = {s: read_scores(output / model / f'run_{s}' / arm / 'eval', eval_seed, counts)
                    for s in seeds}
            arms[arm] = compare(rows, base)
        singles = {s: average(arms[a]['by_seed'][str(s)]['scores'] for a in SINGLES) for s in seeds}
        models[model] = dict(base=base, arms=arms, single_category_mean=compare(singles, base))
    return dict(training_seeds=list(seeds), evaluation_seed=eval_seed, groups=GROUPS,
                scored_examples=counts, models=models)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True, help='Output root of the category SFT runner')
    parser.add_argument('--config', required=True, help='Run configuration containing the model keys')
    parser.add_argument('--seeds', type=int, nargs=3, required=True)
    parser.add_argument('--eval-seed', type=int, required=True)
    parser.add_argument('--base-dir', help='Baseline output root, defaults to --output-dir')
    args = parser.parse_args(argv)
    result = summarize(load(args.config), args.output_dir, args.seeds, args.eval_seed, args.base_dir)
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()

"""Build ten single-label SFT arms and a balanced mixture from their unique IDs.

An external label table can contain just the single-label IDs. Unlisted source
IDs are excluded. Without a table, every source row needs an overlap_count.
"""
import argparse
from collections import Counter
import csv
import json

from .build_data import rank, select_ids
from .common import external, read_rows, save, sha256


GREEDY = 'greedy_search_and_optimization'
CATEGORIES = (
    'direct_implementation_and_utilities',
    'dynamic_programming',
    'graph_structures_and_stateful_systems',
    GREEDY,
    'hashing_counting_and_sets',
    'math_and_number_theory',
    'range_window_and_matrix_processing',
    'sequence_transformations',
    'sorting_and_ordered_processing',
    'string_and_parsing',
)
FIELDS = ('problem_id', 'primary_category', 'prompt', 'response')


def index_rows(rows, name):
    indexed = {}
    for row in rows:
        pid = row.get('problem_id')
        if type(pid) not in (str, int) or not str(pid).strip() or str(pid) in indexed:
            raise ValueError(f'{name} requires nonempty, unique problem IDs')
        indexed[str(pid)] = row
    if not indexed:
        raise ValueError(f'{name} cannot be empty')
    return indexed


def overlap(row):
    value = row.get('overlap_count')
    if isinstance(value, str) and value.strip().isdecimal():
        value = int(value)
    if type(value) is not int or value < 1:
        raise ValueError('Expected a positive integer overlap_count')
    return value


def build_arms(rows, validation, seed, labels=None, rows_per_arm=1706):
    if type(rows_per_arm) is not int or rows_per_arm < len(CATEGORIES):
        raise ValueError('The mixture must include every category')
    source = index_rows(rows, 'Training data')
    if source.keys() & index_rows(validation, 'Validation data').keys():
        raise ValueError('Validation IDs overlap the training source')
    annotations = source if labels is None else index_rows(labels, 'Labels')
    if not annotations.keys() <= source.keys():
        raise ValueError('Labels refer to IDs outside the training source')

    pools = {category: [] for category in CATEGORIES}
    for pid, row in source.items():
        category = row.get('primary_category')
        if category not in pools:
            raise ValueError('Unknown training category')
        if pid not in annotations:
            continue
        label = annotations[pid]
        if label.get('primary_category') != category:
            raise ValueError('Inconsistent primary category')
        count = overlap(label)
        if labels is not None and 'overlap_count' in row and overlap(row) != count:
            raise ValueError('Inconsistent overlap_count')
        if count == 1:
            if any(not isinstance(row.get(k), str) or not row[k].strip() for k in ('prompt', 'response')):
                raise ValueError('Prompts and responses must be nonempty strings')
            pools[category].append(pid)

    per_category, remainder = divmod(rows_per_arm, len(CATEGORIES))
    order = sorted(CATEGORIES, key=lambda c: rank(seed, 'mix_remainder', c, ''))
    extra = set(order[:remainder])
    chosen = {}
    mix = []
    for category, pool in pools.items():
        unique = select_ids(pool, min(rows_per_arm, len(pool)), seed, category, 'single')
        deficit = rows_per_arm - len(unique)
        if deficit and (category != GREEDY or deficit > len(unique)):
            raise ValueError(f'Insufficient single-label examples for {category}')
        repeats = select_ids(unique, deficit, seed, category, 'single_label_repeat_once')
        chosen['only_' + category] = sorted(unique + repeats)
        # The mixture samples from unique problems, even in the repeated arm.
        quota = per_category + int(category in extra)
        mix.extend(select_ids(unique, quota, seed, category, 'mixed_within_single'))
    chosen['balanced_mix_10'] = sorted(mix)
    return {name: [{k: str(source[pid][k]) for k in FIELDS} for pid in ids]
            for name, ids in chosen.items()}


def read_labels(path):
    if path.suffix.lower() == '.csv':
        with path.open(encoding='utf-8-sig', newline='') as stream:
            return list(csv.DictReader(stream))
    return read_rows(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--labels', help='Labels with problem_id, primary_category and overlap_count')
    parser.add_argument('--validation', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--rows-per-arm', type=int, default=1706)
    args = parser.parse_args(argv)
    source = external(args.source)
    validation = external(args.validation)
    labels = external(args.labels) if args.labels else None
    out = external(args.output_dir)
    arms = build_arms(read_rows(source), read_rows(validation), args.seed,
                      read_labels(labels) if labels else None, args.rows_per_arm)
    manifest = dict(source_sha256=sha256(source), validation_sha256=sha256(validation),
                    labels_sha256=sha256(labels) if labels else None, rule='overlap_count == 1',
                    validation_overlap_checked=True, sampling_seed=args.seed,
                    rows_per_arm=args.rows_per_arm, arms={})
    out.mkdir(parents=True, exist_ok=False)
    for name, selected in arms.items():
        path = out / f'{name}.jsonl'
        with path.open('x', encoding='utf-8', newline='\n') as stream:
            for row in selected:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        manifest['arms'][name] = dict(path=path.name, rows=len(selected), sha256=sha256(path),
                                     unique_ids=len({r['problem_id'] for r in selected}),
                                     categories=dict(Counter(r['primary_category'] for r in selected)))
    save(out / 'manifest.json', manifest)
    print(json.dumps({name: len(arm) for name, arm in arms.items()}, indent=2))


if __name__ == '__main__':
    main()

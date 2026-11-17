#!/usr/bin/env python3
"""Summarise sweep runs in runs/sweep/<task>/<name>/s<seed>/ (written by sweeps/submit_stage.sh).

Shows validation scores only, unless --test is given: choose configs on validation, then look
at test once for the final configs.
  python sweeps/collect_results.py                          all stages, reference A_k1
  python sweeps/collect_results.py --stage B --ref A_k10_random
  python sweeps/collect_results.py --stage A --test         final evaluation only
Also writes one row per run to <root>/results.csv."""
import argparse
import json
from pathlib import Path

import pandas as pd

# task -> (macro key, per-target key, lower is better)
PRIMARY = {'regression': ('macro_ST-RAE', 'ST-RAE', True),
           'classification': ('macro_MCC', 'MCC', False)}


def read_run(path, task, with_test):
    macro, per, lower = PRIMARY[task]
    history = path / 'history.jsonl'
    rows = [json.loads(line) for line in history.read_text().splitlines() if line.strip()] \
        if history.exists() else []
    record = {'task': task, 'config': path.parent.name, 'seed': path.name,
              'epochs_run': len(rows), 'best_epoch': None,
              'status': 'done' if (path / 'test_metrics.json').exists() else
                        'unfinished' if rows else 'started'}
    if rows:
        best = (min if lower else max)(rows, key=lambda r: r[macro])
        record['best_epoch'] = best['epoch']
    if record['status'] != 'done':
        return record
    val = json.loads((path / 'validation_metrics.json').read_text())
    record['val'] = val[macro]
    for target, scores in val.items():
        if isinstance(scores, dict):
            record['val_' + target.split('_')[0]] = scores[per]
    if with_test:
        record['test'] = json.loads((path / 'test_metrics.json').read_text())[macro]
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', type=Path, default=Path('runs/sweep'))
    p.add_argument('--stage', help='Only configs whose name starts with <stage>_ (the reference is always shown)')
    p.add_argument('--ref', default='A_k1', help='Reference config for the gain column')
    p.add_argument('--test', action='store_true', help='Also show test scores (final evaluation only)')
    args = p.parse_args()

    runs = [read_run(path, task, args.test)
            for task in PRIMARY for path in sorted((args.root / task).glob('*/s*')) if path.is_dir()]
    if not runs:
        raise SystemExit(f'No runs found under {args.root}')
    frame = pd.DataFrame(runs)
    frame.to_csv(args.root / 'results.csv', index=False)
    if args.stage:
        frame = frame[frame.config.str.startswith(args.stage + '_') | (frame.config == args.ref)]

    pending = frame[frame.status != 'done']
    if len(pending):
        print('Not finished (running, queued or killed):')
        print(pending[['task', 'config', 'seed', 'status', 'epochs_run']].to_string(index=False), '\n')

    done = frame[frame.status == 'done']
    for task, (macro, per, lower) in PRIMARY.items():
        runs_task = done[done.task == task]
        if runs_task.empty:
            continue
        targets = [c for c in runs_task.columns if c.startswith('val_') and runs_task[c].notna().any()]
        values = ['val', *targets] + (['test'] if args.test else [])
        table = runs_task.groupby('config').agg(
            seeds=('seed', 'count'), val_std=('val', 'std'),
            best_epoch=('best_epoch', 'mean'), epochs=('epochs_run', 'max'),
            **{c: (c, 'mean') for c in values})
        if args.ref in table.index:
            ref = table.loc[args.ref, 'val']
            table.insert(1, 'gain', (ref - table.val) if lower else (table.val - ref))
        table = table.sort_values('val', ascending=lower)
        print(f'== {task}: {macro} on validation ({"lower" if lower else "higher"} is better); '
              f'per-target columns are {per}; gain = improvement over {args.ref}')
        print(table.to_string(float_format=lambda x: f'{x:.3f}'), '\n')

    late = done[(done.best_epoch == done.epochs_run) & (done.epochs_run > 1)]
    if len(late):
        print('Best epoch was the LAST epoch (may still be improving; consider more epochs):')
        print(late[['task', 'config', 'seed', 'best_epoch']].to_string(index=False))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Confronto statistico appaiato fra due run, sul validation set.

Regressione: t-test appaiato sulle distanze ST-RAE per molecola (Setup I).
Classificazione: test di McNemar sulle decisioni alla soglia 0.5.

Entrambi i test sono APPAIATI: le due configurazioni vengono valutate sulle
stesse identiche molecole, quindi si confrontano le perdite molecola per
molecola invece delle medie. Molto piu' sensibile.

Uso:
    python compare_runs.py runs/regression/atom_jepa/<A> runs/regression/atom_jepa/<B>

A = riferimento, B = configurazione alternativa.
Per la regressione un valore positivo di differenza significa che B e' PEGGIO.
Per la classificazione un valore positivo significa che B e' MEGLIO.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as st

REG = [f'{c}_pIC50_direct_inhibition' for c in ['CYP1A2', 'CYP2C9', 'CYP2D6', 'CYP3A4']]
CLS = ['CYP2D6_is_TDI', 'CYP3A4_is_TDI']


def paired_t(diff, alpha=0.05):
    """t-test appaiato su differenze gia' calcolate. Come nel notebook 02450."""
    n = len(diff)
    mean = float(np.mean(diff))
    sem = float(st.sem(diff)) if n > 1 else float('nan')
    if not np.isfinite(sem) or sem == 0:
        return mean, (mean, mean), 1.0
    ci = st.t.interval(1 - alpha, df=n - 1, loc=mean, scale=sem)
    p = 2 * st.t.cdf(-abs(mean) / sem, df=n - 1)
    return mean, (float(ci[0]), float(ci[1])), float(p)


def mcnemar(correct_a, correct_b, alpha=0.05):
    """McNemar esatto. n12 = A giusto e B sbagliato, n21 = il contrario."""
    n = len(correct_a)
    n12 = int(np.sum(correct_a & ~correct_b))
    n21 = int(np.sum(~correct_a & correct_b))
    theta = (n12 - n21) / n
    if n12 + n21 == 0:
        return theta, (0.0, 0.0), 1.0, n12, n21
    p = 2 * st.binom.cdf(min(n12, n21), n=n12 + n21, p=0.5)
    q = (n**2 * (n + 1) * (theta + 1) * (1 - theta)
         / (n * (n12 + n21) - (n12 - n21) ** 2))
    f, g = (theta + 1) / 2 * (q - 1), (1 - theta) / 2 * (q - 1)
    if f <= 0 or g <= 0:
        return theta, (float('nan'), float('nan')), min(p, 1.0), n12, n21
    lo, hi = st.beta.interval(1 - alpha, a=f, b=g)
    return theta, (float(lo * 2 - 1), float(hi * 2 - 1)), min(float(p), 1.0), n12, n21


def label(run):
    """Nome leggibile: dice se il run ha usato un dataset esteso."""
    cfg = run / 'config.json'
    if cfg.exists():
        text = cfg.read_text()
        for name in ['data_recal', 'data_mix']:
            if name in text:
                return f'{run.name} [{name}]'
    return f'{run.name} [base]'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_a', type=Path, help='run di riferimento')
    ap.add_argument('run_b', type=Path, help='run alternativo')
    ap.add_argument('--data', type=Path, default=Path('data'),
                    help='cartella con le etichette vere (val.csv)')
    ap.add_argument('--alpha', type=float, default=0.05)
    args = ap.parse_args()

    task = 'regression' if 'regression' in str(args.run_a) else 'classification'
    targets = REG if task == 'regression' else CLS
    truth = pd.read_csv(args.data / task / 'val.csv')

    frames = []
    for run in (args.run_a, args.run_b):
        path = run / 'validation_predictions.csv'
        if not path.exists():
            raise SystemExit(f'Manca {path}')
        frames.append(pd.read_csv(path))
    pred_a, pred_b = frames

    print('=' * 78)
    print(f'TASK: {task}   (validation set, {len(truth)} molecole)')
    print(f'  A = {label(args.run_a)}')
    print(f'  B = {label(args.run_b)}')
    print('=' * 78)

    # Allinea per nome molecola: non fidarsi dell'ordine delle righe.
    key = 'Molecule_Name'
    a = truth[[key]].merge(pred_a, on=key, how='left', suffixes=('', '_pa'))
    b = truth[[key]].merge(pred_b, on=key, how='left', suffixes=('', '_pb'))
    if a[targets].isna().all(axis=None) or b[targets].isna().all(axis=None):
        raise SystemExit('Allineamento fallito: controlla che i run siano dello stesso task')

    summary = {}
    for target in targets:
        y = truth[target].to_numpy(dtype=float)
        mask = np.isfinite(y)
        if not mask.sum():
            continue
        ya = a[target].to_numpy(dtype=float)[mask]
        yb = b[target].to_numpy(dtype=float)[mask]
        yt = y[mask]

        print(f'\n--- {target}   (n = {mask.sum()})')

        if task == 'regression':
            low = truth[target + '_conf_low'].to_numpy(dtype=float)[mask]
            high = truth[target + '_conf_high'].to_numpy(dtype=float)[mask]
            dist = lambda p: np.maximum(low - p, 0) + np.maximum(p - high, 0)
            denom = dist(np.full_like(yt, yt.mean())).sum()
            da, db = dist(ya), dist(yb)
            strae_a, strae_b = da.sum() / denom, db.sum() / denom
            # Differenza per molecola, riportata in unita' di ST-RAE.
            scale = len(yt) / denom
            mean, ci, p = paired_t(db - da, args.alpha)
            print(f'  ST-RAE   A = {strae_a:.4f}    B = {strae_b:.4f}'
                  f'    differenza = {strae_b - strae_a:+.4f}')
            print(f'  IC 95% della differenza: [{ci[0]*scale:+.4f}, {ci[1]*scale:+.4f}]')
            print(f'  p-value: {p:.4f}   ->  {verdict(p, args.alpha, strae_b < strae_a)}')
            summary[target] = {'A': strae_a, 'B': strae_b, 'diff': strae_b - strae_a,
                               'ci': [ci[0]*scale, ci[1]*scale], 'p': p, 'n': int(mask.sum())}
        else:
            ca = (ya >= .5) == (yt >= .5)
            cb = (yb >= .5) == (yt >= .5)
            theta, ci, p, n12, n21 = mcnemar(ca, cb, args.alpha)
            print(f'  accuratezza   A = {ca.mean():.4f}    B = {cb.mean():.4f}')
            print(f'  A giusto/B sbagliato: {n12}     A sbagliato/B giusto: {n21}')
            print(f'  differenza (A-B) = {theta:+.4f}   IC 95%: [{ci[0]:+.4f}, {ci[1]:+.4f}]')
            print(f'  p-value: {p:.4f}   ->  {verdict(p, args.alpha, n21 > n12)}')
            summary[target] = {'acc_A': float(ca.mean()), 'acc_B': float(cb.mean()),
                               'n12': n12, 'n21': n21, 'theta': theta,
                               'ci': list(ci), 'p': p, 'n': int(mask.sum())}

    print('\n' + '=' * 78)
    print('Nota: il t-test appaiato assume perdite indipendenti fra molecole (Setup I).')
    print('Un p-value alto NON dimostra che i modelli siano equivalenti: dice solo')
    print('che i dati non bastano a distinguerli.')
    print('=' * 78)
    out = Path('comparison_%s.json' % task)
    out.write_text(json.dumps({'A': str(args.run_a), 'B': str(args.run_b),
                               'task': task, 'per_target': summary}, indent=2))
    print(f'\nSalvato in {out}')


def verdict(p, alpha, b_better):
    if p >= alpha:
        return 'differenza NON significativa'
    return 'B significativamente MEGLIO' if b_better else 'B significativamente PEGGIO'


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Costruisce un dataset esteso: dati del progetto + dataset surrogato Novartis.

Cosa fa, nell'ordine:
  1. pulisce gli SMILES surrogati (toglie sali, canonicalizza, scarta gli invalidi)
  2. rimuove i duplicati interni
  3. rimuove OGNI molecola che compare in qualunque split del progetto
     (val e test per non falsare la valutazione, train perche' li' c'e' gia'
      l'etichetta sperimentale, che e' migliore)
  4. mappa log_kobs -> etichetta binaria TDI scartando i 'weak positive'
  5. opzionale: ricalibra i pIC50 surrogati su media e deviazione standard
     del training set del progetto (--mode recalibrate)
  6. genera i conformeri 3D con lo STESSO protocollo di prepare_data.py
  7. scrive una nuova cartella dati con train esteso e val/test INVARIATI

Uso:
    python integrate_surrogate.py --out data_mix
    python integrate_surrogate.py --out data_recal --mode recalibrate
    python integrate_surrogate.py --out data_mix --limit 50   # prova veloce

I file originali in data/ non vengono modificati. I conformeri nuovi vengono
scritti in data/conformers/, che e' indicizzata per hash dello SMILES: aggiungere
file non tocca nulla di esistente, e cosi' non si duplicano gigabyte su disco.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')

REG = [f'{c}_pIC50_direct_inhibition' for c in ['CYP1A2', 'CYP2C9', 'CYP2D6', 'CYP3A4']]
CLS = ['CYP2D6_is_TDI', 'CYP3A4_is_TDI']
# colonna surrogata -> colonna del progetto
PIC50 = {'pIC50_CYP3A4': 'CYP3A4_pIC50_direct_inhibition',
         'pIC50_CYP2C9': 'CYP2C9_pIC50_direct_inhibition',
         'pIC50_CYP2D6': 'CYP2D6_pIC50_direct_inhibition'}
# CYP1A2 resta assente: e' il controllo negativo.
KOBS_NEG, KOBS_POS = 0.01, 0.025   # soglie del paper Novartis


def clean_smiles(smiles):
    """Frammento piu' grande, canonicalizzato. None se non interpretabile."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    if not frags:
        return None
    best = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    if best.GetNumHeavyAtoms() < 3:
        return None
    try:
        return Chem.MolToSmiles(best, isomericSmiles=True)
    except Exception:
        return None


def conformer(job):
    """Stesso protocollo di prepare_data.py: 1 conformero, seed 42, MMFF 500."""
    from atom_jepa.conformers import smiles_to_samples
    key, smiles, folder = job
    path = Path(folder) / f'{key}.npz'
    if path.exists():
        return key, ''
    try:
        sample = smiles_to_samples(smiles, num_conformers=1, seed=42, mmff_max_iters=500)[0]
        np.savez_compressed(path, z=sample['atomic_numbers'].numpy(),
                            pos=sample['node_coordinates'].numpy())
        return key, ''
    except Exception as exc:
        return key, str(exc)


def log(msg):
    print(msg, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--surrogate', type=Path, default=Path('novartis_surrogate_clean.csv'))
    p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, required=True, help='nuova cartella dati')
    p.add_argument('--mode', choices=['mix', 'recalibrate'], default='mix')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--limit', type=int, help='prova veloce: solo N molecole surrogate')
    args = p.parse_args()

    if not args.surrogate.exists():
        sys.exit(f'Manca {args.surrogate}')
    if not (args.data / 'regression' / 'train.csv').exists():
        sys.exit(f'Manca {args.data}/regression/train.csv: esegui prima prepare_data.sh')
    if args.out.exists():
        sys.exit(f'{args.out} esiste gia\': scegli un nome nuovo o cancellala')

    splits = {(t, n): pd.read_csv(args.data / t / f'{n}.csv')
              for t in ['regression', 'classification'] for n in ['train', 'val', 'test']}

    # ------------------------------------------------------------------ 1-3
    sur = pd.read_csv(args.surrogate)
    if args.limit:
        sur = sur.head(args.limit).copy()
    start = len(sur)
    log(f'Surrogato di partenza: {start} molecole')

    log('Pulizia SMILES (toglie sali, canonicalizza)...')
    sur['canonical_smiles'] = sur.Structure.map(clean_smiles)
    sur = sur[sur.canonical_smiles.notna()].copy()
    log(f'  interpretabili: {len(sur)}')

    before = len(sur)
    sur = sur.drop_duplicates('canonical_smiles').copy()
    log(f'  duplicati rimossi: {before - len(sur)}')

    project = set()
    for key, frame in splits.items():
        project |= set(frame.canonical_smiles)
    before = len(sur)
    sur = sur[~sur.canonical_smiles.isin(project)].copy()
    log(f'  sovrapposti al progetto, rimossi: {before - len(sur)}')
    log(f'  molecole surrogate usabili: {len(sur)}')

    # -------------------------------------------------------------------- 4
    kobs = 10 ** sur.log_kobs
    weak = (kobs >= KOBS_NEG) & (kobs <= KOBS_POS)
    sur['CYP3A4_is_TDI'] = np.where(kobs > KOBS_POS, 1., 0.)
    sur.loc[weak, 'CYP3A4_is_TDI'] = np.nan      # zona grigia scartata
    sur['CYP2D6_is_TDI'] = np.nan                # non coperto dal surrogato
    log(f'TDI: {int((sur.CYP3A4_is_TDI == 1).sum())} positivi, '
        f'{int((sur.CYP3A4_is_TDI == 0).sum())} negativi, '
        f'{int(weak.sum())} weak scartati')

    # -------------------------------------------------------------------- 5
    calibration = {}
    for sur_col, proj_col in PIC50.items():
        values = sur[sur_col].astype(float)
        if args.mode == 'recalibrate':
            # Statistiche SOLO dal training del progetto: nessuna fuga da val/test.
            ref = splits[('regression', 'train')][proj_col].dropna()
            mu_p, sd_p = float(ref.mean()), float(ref.std())
            mu_s, sd_s = float(values.mean()), float(values.std())
            values = (values - mu_s) / max(sd_s, 1e-9) * sd_p + mu_p
            calibration[proj_col] = {'train_mean': mu_p, 'train_std': sd_p,
                                     'surrogate_mean': mu_s, 'surrogate_std': sd_s}
            log(f'  ricalibrato {proj_col}: {mu_s:.2f}+-{sd_s:.2f} -> {mu_p:.2f}+-{sd_p:.2f}')
        sur[proj_col] = values.round(4)
    sur['CYP1A2_pIC50_direct_inhibition'] = np.nan   # controllo negativo

    # -------------------------------------------------------------------- 6
    sur['SMILES'] = sur.canonical_smiles
    sur['key'] = sur.SMILES.map(lambda s: hashlib.sha256(s.encode()).hexdigest())
    sur['Molecule_Name'] = ['SURR-' + k[:12] for k in sur.key]
    sur['split'] = 'train'
    sur['is_surrogate'] = 1

    folder = args.data / 'conformers'
    folder.mkdir(parents=True, exist_ok=True)
    todo = [(r.key, r.SMILES, str(folder)) for r in sur.itertuples()
            if not (folder / f'{r.key}.npz').exists()]
    log(f'Conformeri da generare: {len(todo)} (con {args.workers} processi)')
    failed = set()
    if todo:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for i, (key, error) in enumerate(pool.map(conformer, todo, chunksize=16), 1):
                if error:
                    failed.add(key)
                if i % 500 == 0:
                    log(f'  {i}/{len(todo)}')
    log(f'  falliti: {len(failed)}')
    sur = sur[~sur.key.isin(failed)].copy()

    # -------------------------------------------------------------------- 7
    args.out.mkdir(parents=True)
    conf_link = args.out / 'conformers'
    try:
        conf_link.symlink_to(folder.resolve(), target_is_directory=True)
    except OSError:
        shutil.copytree(folder, conf_link)
    shutil.copy(args.data / 'manifest.json', args.out / 'manifest.json')

    counts = {}
    for task, targets in [('regression', REG), ('classification', CLS)]:
        (args.out / task).mkdir()
        columns = list(splits[(task, 'train')].columns)
        extra = sur.reindex(columns=columns).copy()
        extra['is_surrogate'] = 1
        base = splits[(task, 'train')].copy()
        base['is_surrogate'] = 0
        # Tiene solo le righe surrogate che hanno almeno un'etichetta per questo task.
        extra = extra[extra[targets].notna().any(axis=1)]
        train = pd.concat([base, extra], ignore_index=True)
        train.to_csv(args.out / task / 'train.csv', index=False)
        for name in ['val', 'test']:   # invariati, copiati tali e quali
            shutil.copy(args.data / task / f'{name}.csv', args.out / task / f'{name}.csv')
        counts[task] = {'train_reale': len(base), 'train_surrogato': len(extra),
                        'train_totale': len(train)}
        log(f'{task}: {len(base)} reali + {len(extra)} surrogate = {len(train)}')

    report = {'mode': args.mode, 'surrogate_file': str(args.surrogate),
              'surrogate_input_rows': start, 'surrogate_used': len(sur),
              'conformer_failures': len(failed), 'counts': counts,
              'tdi_thresholds': {'negative_below': KOBS_NEG, 'positive_above': KOBS_POS,
                                 'weak_positive': 'scartati'},
              'calibration': calibration,
              'not_covered': ['CYP1A2_pIC50_direct_inhibition', 'CYP2D6_is_TDI']}
    (args.out / 'integration_report.json').write_text(json.dumps(report, indent=2))
    log('\n' + json.dumps(report, indent=2))
    log(f'\nFatto. Usa questa cartella con:  data={args.out}')


if __name__ == '__main__':
    main()

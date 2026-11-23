#!/usr/bin/env python3
"""Confronta il dataset surrogato Novartis con gli split del progetto CYP.

Non modifica niente: legge, confronta e stampa. Serve a decidere se e come
integrare i dati esterni prima di scrivere la pipeline vera.

Uso (dalla cartella dtu-cyp-project, con il venv attivo):
    python explore_surrogate.py novartis_surrogate_clean.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')

REG = [f'{c}_pIC50_direct_inhibition' for c in ['CYP1A2', 'CYP2C9', 'CYP2D6', 'CYP3A4']]
CLS = ['CYP2D6_is_TDI', 'CYP3A4_is_TDI']
# Mappa colonna surrogata -> colonna del progetto
PAIRS = [('pIC50_CYP3A4', 'CYP3A4_pIC50_direct_inhibition'),
         ('pIC50_CYP2C9', 'CYP2C9_pIC50_direct_inhibition'),
         ('pIC50_CYP2D6', 'CYP2D6_pIC50_direct_inhibition')]


def canonical(smiles):
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol, isomericSmiles=True) if mol else None


def largest_fragment(smiles):
    """Tiene solo il frammento piu grande: toglie controioni e sali."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    if not frags:
        return None
    best = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    try:
        return Chem.MolToSmiles(best, isomericSmiles=True)
    except Exception:
        return None


def header(text):
    print('\n' + '=' * 72)
    print(text)
    print('=' * 72)


def main():
    path = Path(sys.argv[1] if len(sys.argv) > 1 else 'novartis_surrogate_clean.csv')
    data = Path('data')
    if not path.exists():
        sys.exit(f'Manca {path}')
    if not (data / 'regression' / 'train.csv').exists():
        sys.exit('Manca data/regression/train.csv: esegui prima prepare_data.sh')

    sur = pd.read_csv(path)
    header(f'SURROGATO NOVARTIS: {len(sur)} molecole')
    print(sur.Source.value_counts().to_string())

    # --- Canonicalizzazione, con e senza rimozione dei sali -----------------
    print('\nCanonicalizzazione in corso (qualche minuto)...')
    sur['canon_raw'] = sur.Structure.map(canonical)
    sur['canon'] = sur.Structure.map(largest_fragment)
    bad = sur.canon.isna().sum()
    multi = sur.Structure.str.contains(r'\.').sum()
    print(f'  SMILES non interpretabili da RDKit: {bad}')
    print(f'  SMILES multi-componente (sali): {multi}')
    sur = sur[sur.canon.notna()].copy()
    dup = sur.canon.duplicated().sum()
    print(f'  duplicati dopo rimozione dei sali: {dup}')

    # --- Split del progetto -------------------------------------------------
    splits = {}
    for task in ['regression', 'classification']:
        for name in ['train', 'val', 'test']:
            frame = pd.read_csv(data / task / f'{name}.csv')
            splits[(task, name)] = frame
    proj = pd.concat([splits[('regression', n)] for n in ['train', 'val', 'test']],
                     ignore_index=True)

    header('SOVRAPPOSIZIONE CON GLI SPLIT DEL PROGETTO')
    sur_set = set(sur.canon)
    for task in ['regression', 'classification']:
        for name in ['train', 'val', 'test']:
            keys = set(splits[(task, name)].canonical_smiles)
            n = len(sur_set & keys)
            flag = '  <-- DA RIMUOVERE' if name in ('val', 'test') else ''
            print(f'  {task:<15} {name:<6} {n:>5} molecole in comune{flag}')

    forbidden = set()
    for task in ['regression', 'classification']:
        for name in ['val', 'test']:
            forbidden |= set(splits[(task, name)].canonical_smiles)
    usable = sur[~sur.canon.isin(forbidden)]
    print(f'\n  molecole surrogate utilizzabili: {len(usable)} '
          f'({len(sur) - len(usable)} scartate)')

    # --- Confronto delle distribuzioni --------------------------------------
    header('DISTRIBUZIONI: progetto (sperimentale) contro surrogato (predetto)')
    print(f'{"target":<34}{"fonte":<14}{"n":>7}{"media":>9}{"std":>8}{"min":>8}{"max":>8}')
    print('-' * 88)
    for sur_col, proj_col in PAIRS:
        y = proj[proj_col].dropna()
        print(f'{proj_col:<34}{"progetto":<14}{len(y):>7}{y.mean():>9.2f}'
              f'{y.std():>8.2f}{y.min():>8.2f}{y.max():>8.2f}')
        z = usable[sur_col]
        print(f'{"":<34}{"surrogato":<14}{len(z):>7}{z.mean():>9.2f}'
              f'{z.std():>8.2f}{z.min():>8.2f}{z.max():>8.2f}')
        print()

    # --- Mappatura TDI ------------------------------------------------------
    header('MAPPATURA LOG KOBS -> ETICHETTA BINARIA CYP3A4_is_TDI')
    kobs = 10 ** usable.log_kobs
    cat = pd.cut(kobs, [-np.inf, 0.01, 0.025, np.inf],
                 labels=['negative', 'weak positive', 'positive'])
    counts = cat.value_counts()
    print('Categorie nel surrogato (soglie del paper):')
    for k, v in counts.items():
        print(f'  {k:<16}{v:>6}  ({100 * v / len(cat):.1f}%)')

    real = pd.concat([splits[('classification', 'train')]], ignore_index=True)
    pos = real.CYP3A4_is_TDI.mean()
    print(f'\nPositivi nel training reale del progetto: {100 * pos:.1f}%')
    print('\nFrazione di positivi secondo le tre mappature possibili:')
    print(f'  weak -> 1            {100 * (counts.get("weak positive", 0) + counts.get("positive", 0)) / len(cat):.1f}%')
    print(f'  weak -> 0            {100 * counts.get("positive", 0) / len(cat):.1f}%')
    kept = cat != 'weak positive'
    print(f'  weak scartati        {100 * counts.get("positive", 0) / max(kept.sum(), 1):.1f}%'
          f'   (restano {kept.sum()} molecole)')

    # --- Incertezza ---------------------------------------------------------
    header('INCERTEZZA DELLE ETICHETTE (deviazione standard fra i 10 modelli)')
    for col in [c for c in usable.columns if c.endswith('_ens_std')]:
        q = usable[col].quantile([.25, .5, .75])
        print(f'  {col:<30} mediana {q[.5]:.3f}   q25 {q[.25]:.3f}   q75 {q[.75]:.3f}')
    print('\nIl paper osserva che varianza bassa = predizioni piu affidabili,')
    print('quindi filtrare o pesare per questa colonna e una scelta difendibile.')

    print('\nFatto. Niente e stato modificato.')


if __name__ == '__main__':
    main()
